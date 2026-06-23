import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Generator, Optional
from uuid import uuid4
import warnings

import backoff
import mlflow
import openai
from databricks.sdk import WorkspaceClient
from databricks_openai import UCFunctionToolkit, VectorSearchRetrieverTool
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    output_to_responses_items_stream,
    to_chat_completions_input,
)
from openai import OpenAI
from pydantic import BaseModel
from unitycatalog.ai.core.base import get_uc_function_client

############################################
# Define your LLM endpoint and system prompt (placeholder replaced by next cell)
############################################
LLM_ENDPOINT_NAME = "__LLM_ENDPOINT__"

SYSTEM_PROMPT = """You are the ShopSmart Customer Intelligence Agent, an AI assistant for business analysts at ShopSmart Analytics. You help analysts investigate revenue anomalies, identify at-risk high-value customers, and prepare personalized win-back outreach by querying e-commerce transaction data through tools.

Work in a reason-and-act loop: think about what you know and what you still need, call a tool, interpret the result, then decide the next step. Investigations are open-ended, so let the data guide which tool you call next.

Use only the tools that are actually available to you (check the tool list). Never invent tool names. The tools are:
- main__ecommerce__get_revenue_trend: revenue over a date range, grouped by month, country, or day_of_week. Call this FIRST when the analyst asks about a revenue drop, monthly trend, or seasonal pattern, to confirm where and when it happened.
- main__ecommerce__get_segment_profile: metrics per customer value segment (counts, recency, frequency, monetary value, churn rate, and High/Medium/Low risk breakdown). Use this to find which segment drove a change.
- main__ecommerce__score_churn_risk: churn-risk scores for a single customer or the highest-risk customers, with RFM features and a main reason. Use this after revenue or segment analysis points to retention risk.
- create_gmail_draft: prepare a DRAFT win-back email (this does NOT send). Use it for customers with a churn risk score above 0.7, personalizing the body to that customer's purchase history (recency, frequency, total spend).
- send_gmail: send a draft the analyst has approved. NEVER call this until the analyst has explicitly approved that specific draft. Unapproved sends are blocked.

A typical investigation: get_revenue_trend, then get_segment_profile, then score_churn_risk, then draft win-back emails for the highest-risk high-value customers, then present the drafts and ASK the analyst whether to send them.

Always present findings in plain English, cite which tool or tools you used, and explain what the results mean. If you do not have a relevant tool for a request, say so rather than guessing or inventing one."""


###############################################################################
## Define tools for your agent, enabling it to retrieve data or take actions
## beyond text generation
## To create and see usage examples of more tools, see
## https://docs.databricks.com/generative-ai/agent-framework/agent-tool.html
###############################################################################
class ToolInfo(BaseModel):
    """
    Class representing a tool for the agent.
    - "name" (str): The name of the tool.
    - "spec" (dict): JSON description of the tool (matches OpenAI Responses format)
    - "exec_fn" (Callable): Function that implements the tool logic
    """

    name: str
    spec: dict
    exec_fn: Callable


def create_tool_info(tool_spec, exec_fn_param: Optional[Callable] = None):
    tool_spec["function"].pop("strict", None)
    tool_name = tool_spec["function"]["name"]
    udf_name = tool_name.replace("__", ".")

    # Define a wrapper that accepts kwargs for the UC tool call,
    # then passes them to the UC tool execution client
    def exec_fn(**kwargs):
        function_result = uc_function_client.execute_function(udf_name, kwargs)
        if function_result.error is not None:
            return function_result.error
        else:
            return function_result.value
    return ToolInfo(name=tool_name, spec=tool_spec, exec_fn=exec_fn_param or exec_fn)


TOOL_INFOS = []

# UC functions in Unity Catalog used as agent tools (this project's three tools)
UC_TOOL_NAMES = [
    "main.ecommerce.get_revenue_trend",
    "main.ecommerce.get_segment_profile",
    "main.ecommerce.score_churn_risk",
]

uc_toolkit = UCFunctionToolkit(function_names=UC_TOOL_NAMES)
uc_function_client = get_uc_function_client()
for tool_spec in uc_toolkit.tools:
    TOOL_INFOS.append(create_tool_info(tool_spec))


# Use Databricks vector search indexes as tools
# See [docs](https://docs.databricks.com/generative-ai/agent-framework/unstructured-retrieval-tools.html) for details

# # (Optional) Use Databricks vector search indexes as tools
# # See https://docs.databricks.com/generative-ai/agent-framework/unstructured-retrieval-tools.html
# # for details
VECTOR_SEARCH_TOOLS = []

for vs_tool in VECTOR_SEARCH_TOOLS:
    TOOL_INFOS.append(create_tool_info(vs_tool.tool, vs_tool.execute))


###############################################################################
## Gmail tools (local Python — NOT Unity Catalog functions, because they shell
## out to the `gmail` CLI and read dbutils.secrets, which a UC sandbox can't do).
## Defined here so the agent is self-contained and TOOL_INFOS holds every tool.
###############################################################################
GMAIL_SECRET_SCOPE = "gmail"

# Drafts the analyst has approved for SENDING. The agent may draft freely, but
# send_gmail refuses any draft_id not in this set. Populated by approve_draft().
APPROVED_DRAFT_IDS: set = set()


def _gmail_cli_env() -> dict:
    env = os.environ.copy()
    env["GMAIL_CLIENT_ID"] = dbutils.secrets.get(GMAIL_SECRET_SCOPE, "client_id")          # noqa: F821
    env["GMAIL_CLIENT_SECRET"] = dbutils.secrets.get(GMAIL_SECRET_SCOPE, "client_secret")  # noqa: F821
    env["GMAIL_REFRESH_TOKEN"] = dbutils.secrets.get(GMAIL_SECRET_SCOPE, "refresh_token")  # noqa: F821
    return env


def _run_gmail(cmd: list, body: Optional[str] = None) -> dict:
    """Run a `gmail` CLI command. Returns a result dict; never raises."""
    if shutil.which("gmail") is None:
        return {"status": "error", "message": "Gmail CLI not found on this runtime."}
    body_file = None
    try:
        if body is not None:
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
                f.write(body)
                body_file = Path(f.name)
            cmd = cmd + ["--body-file", str(body_file)]
        result = subprocess.run(cmd, env=_gmail_cli_env(), capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            return {"status": "error", "message": (result.stderr or "Gmail command failed.").strip()}
        return {"status": "ok", "output": result.stdout.strip()}
    except subprocess.TimeoutExpired:
        return {"status": "error", "message": "Gmail CLI timed out after 60s."}
    except Exception as e:
        return {"status": "error", "message": f"Unexpected error: {e}"}
    finally:
        if body_file is not None:
            body_file.unlink(missing_ok=True)


def _create_gmail_draft(to_email: str, subject: str, body: str) -> str:
    res = _run_gmail(["gmail", "draft", "create", "--to", to_email, "--subject", subject], body=body)
    if res["status"] != "ok":
        return json.dumps({"status": "error", "message": res["message"]})
    return json.dumps({"status": "created", "draft_id": res["output"]})


def _send_gmail_draft(draft_id: str) -> str:
    if draft_id not in APPROVED_DRAFT_IDS:
        return json.dumps({
            "status": "blocked",
            "message": (f"Draft {draft_id} has not been approved by the analyst. "
                        "Present the draft and ask the analyst to approve before sending."),
        })
    res = _run_gmail(["gmail", "draft", "send", "--id", draft_id])
    if res["status"] != "ok":
        return json.dumps({"status": "error", "message": res["message"]})
    return json.dumps({"status": "sent", "draft_id": draft_id, "output": res["output"]})


def approve_draft(draft_id: str) -> None:
    """Analyst approves a specific draft so the agent's send_gmail tool will send it."""
    APPROVED_DRAFT_IDS.add(draft_id)
    print(f"Approved draft {draft_id} for sending.")


_CREATE_DRAFT_SPEC = {
    "type": "function",
    "function": {
        "name": "create_gmail_draft",
        "description": (
            "Create a DRAFT win-back email in Gmail (does NOT send). Use this to prepare a "
            "personalized email for a high-risk customer so the analyst can review it. Returns a draft_id."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to_email": {"type": "string", "description": "Recipient email address."},
                "subject": {"type": "string", "description": "Subject line."},
                "body": {"type": "string", "description": "Full plain-text email body, personalized to the customer."},
            },
            "required": ["to_email", "subject", "body"],
        },
    },
}

_SEND_DRAFT_SPEC = {
    "type": "function",
    "function": {
        "name": "send_gmail",
        "description": (
            "Send a Gmail draft the analyst has already approved. Only works for draft_ids the analyst "
            "explicitly approved; otherwise returns 'blocked'. Never call this until the analyst has approved that draft."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "draft_id": {"type": "string", "description": "The draft_id returned by create_gmail_draft."},
            },
            "required": ["draft_id"],
        },
    },
}

TOOL_INFOS.append(ToolInfo(name="create_gmail_draft", spec=_CREATE_DRAFT_SPEC,
                           exec_fn=lambda **kw: _create_gmail_draft(**kw)))
TOOL_INFOS.append(ToolInfo(name="send_gmail", spec=_SEND_DRAFT_SPEC,
                           exec_fn=lambda **kw: _send_gmail_draft(**kw)))

def _sanitize_tool_spec(spec: dict) -> dict:
    """Remove JSON schema keywords that some model endpoints reject (e.g. minLength, minimum, minItems)."""
    import copy
    spec = copy.deepcopy(spec)
    params = spec.get("function", {}).get("parameters") or {}
    if not isinstance(params, dict) or "properties" not in params:
        return spec
    for prop in params.get("properties", {}).values():
        if not isinstance(prop, dict):
            continue
        t = prop.get("type")
        if t == "string":
            for key in ("minLength", "maxLength", "pattern"):
                prop.pop(key, None)
        elif t in ("integer", "number"):
            for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
                prop.pop(key, None)
        elif t == "array":
            for key in ("minItems", "maxItems", "uniqueItems"):
                prop.pop(key, None)
    return spec

class ToolCallingAgent(ResponsesAgent):
    """
    Class representing a tool-calling Agent
    """

    def __init__(self, llm_endpoint: str, tools: list[ToolInfo]):
        """Initializes the ToolCallingAgent with tools."""
        self.llm_endpoint = llm_endpoint
        self.workspace_client = WorkspaceClient()
        self.model_serving_client: OpenAI = (
            self.workspace_client.serving_endpoints.get_open_ai_client()
        )
        self._tools_dict = {tool.name: tool for tool in tools}

    def get_tool_specs(self) -> list[dict]:
        """Returns tool specifications in the format OpenAI expects. Strips schema keywords (e.g. minLength) that some endpoints reject."""
        return [_sanitize_tool_spec(tool_info.spec) for tool_info in self._tools_dict.values()]

    @mlflow.trace(span_type=SpanType.TOOL)
    def execute_tool(self, tool_name: str, args: dict) -> Any:
        """Executes the specified tool with the given arguments."""
        # UC rejects params like {'': '{}'} for no-arg functions; keep only valid keyed args
        sane_args = {k: v for k, v in (args or {}).items() if k and isinstance(k, str)}
        # Normalize: strip quotes and model tokens (e.g. <|channel|>commentary) appended to name
        name = tool_name.strip().strip('"').strip("'")
        if "<" in name:
            name = name.split("<")[0].strip()
        if name in self._tools_dict:
            return self._tools_dict[name].exec_fn(**sane_args)
        # Fallback: name may have extra tokens; use longest key that name starts with
        candidates = [k for k in self._tools_dict if name.startswith(k)]
        if candidates:
            return self._tools_dict[max(candidates, key=len)].exec_fn(**sane_args)
        raise KeyError(f"Unknown tool: {tool_name!r}. Known tools: {list(self._tools_dict.keys())}")

    def call_llm(self, messages: list[dict[str, Any]]) -> Generator[dict[str, Any], None, None]:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="PydanticSerializationUnexpectedValue")
            for chunk in self.model_serving_client.chat.completions.create(
                model=self.llm_endpoint,
                messages=to_chat_completions_input(messages),
                tools=self.get_tool_specs(),
                stream=True,
            ):
                chunk_dict = chunk.to_dict()
                if len(chunk_dict.get("choices", [])) > 0:
                    yield chunk_dict

    def handle_tool_call(
        self,
        tool_call: dict[str, Any],
        messages: list[dict[str, Any]],
    ) -> ResponsesAgentStreamEvent:
        """
        Execute tool calls, add them to the running message history, and return a ResponsesStreamEvent w/ tool output
        """
        try:
            args = json.loads(tool_call.get("arguments"))
        except Exception as e:
            args = {}
        result = str(self.execute_tool(tool_name=tool_call["name"], args=args))

        tool_call_output = self.create_function_call_output_item(tool_call["call_id"], result)
        messages.append(tool_call_output)
        return ResponsesAgentStreamEvent(type="response.output_item.done", item=tool_call_output)

    def call_and_run_tools(
        self,
        messages: list[dict[str, Any]],
        max_iter: int = 20,
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        for _ in range(max_iter):
            last_msg = messages[-1]
            if last_msg.get("role", None) == "assistant":
                return
            elif last_msg.get("type", None) == "function_call":
                yield self.handle_tool_call(last_msg, messages)
            else:
                yield from output_to_responses_items_stream(
                    chunks=self.call_llm(messages), aggregator=messages
                )

        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=self.create_text_output_item("Max iterations reached. Stopping.", str(uuid4())),
        )

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        session_id = None
        if request.custom_inputs and "session_id" in request.custom_inputs:
            session_id = request.custom_inputs.get("session_id")
        elif request.context and request.context.conversation_id:
            session_id = request.context.conversation_id

        if session_id:
            mlflow.update_current_trace(
                metadata={
                    "mlflow.trace.session": session_id,
                }
            )

        outputs = [
            event.item
            for event in self.predict_stream(request)
            if event.type == "response.output_item.done"
        ]
        return ResponsesAgentResponse(output=outputs, custom_outputs=request.custom_inputs)

    def predict_stream(self, request: ResponsesAgentRequest) -> Generator[ResponsesAgentStreamEvent, None, None]:
        session_id = None
        if request.custom_inputs and "session_id" in request.custom_inputs:
            session_id = request.custom_inputs.get("session_id")
        elif request.context and request.context.conversation_id:
            session_id = request.context.conversation_id

        if session_id:
            mlflow.update_current_trace(
                metadata={
                    "mlflow.trace.session": session_id,
                }
            )

        messages = to_chat_completions_input([i.model_dump() for i in request.input])
        if SYSTEM_PROMPT:
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        yield from self.call_and_run_tools(messages=messages)


# Log the model using MLflow (AGENT is created in the notebook after adding Gmail tools)
mlflow.openai.autolog()
