"""A small provider-agnostic ReAct loop: the model chooses tools (JSON actions), observes results, and finally answers."""
from __future__ import annotations

import json
from typing import Any, Callable

from ..tools.registry import ToolError
from .base import Ctx


def react(ctx: Ctx, task: str, system: str, goal: str, tools_doc: str, tool_impl: dict[str, Callable[[dict], Any]], final_schema: str,
          max_steps: int = 5, payload: dict | None = None) -> dict:
    sys_p = (f"{system}\nYou can use tools. At every step reply with ONE JSON object, either\n"
             '{"thought":"short reasoning","action":"tool","tool":"<name>","args":{...}}  to call a tool, or\n'
             f'{{"thought":"...","action":"final","final":{final_schema}}}  when you have enough evidence.\n'
             f"Available tools:\n{tools_doc}\nPrefer few, targeted tool calls. Never fabricate observations.")
    scratch: list[dict] = []
    trace: list[dict] = []
    for step in range(max_steps):
        user = goal + ("\n\nOBSERVATIONS SO FAR:\n" + "\n".join(f"[{i + 1}] {s['tool']}({json.dumps(s['args'], ensure_ascii=False)[:120]}) → {s['obs'][:1800]}" for i, s in enumerate(scratch)) if scratch else "")
        if step == max_steps - 1:
            user += "\n\nYou must now reply with action=final."
        out = ctx.llm.json(f"{task}_step", sys_p, user, payload={**(payload or {}), "scratch": scratch, "step": step, "goal": goal}, max_tokens=3000)
        if not isinstance(out, dict):
            break
        ctx.log("thought", str(out.get("thought") or "")[:240], step=step)
        if out.get("action") == "final" or "final" in out:
            fin = out.get("final") or {}
            fin["_trace"] = trace
            return fin
        name, args = out.get("tool"), out.get("args") or {}
        if name not in tool_impl:
            scratch.append({"tool": str(name), "args": args, "obs": f"error: unknown tool; choose from {list(tool_impl)}"})
            continue
        try:
            obs = tool_impl[name](args)
            txt = json.dumps(obs, ensure_ascii=False, default=str)
        except ToolError as e:
            txt = f"tool error: {e}"
        except Exception as e:  # noqa: BLE001
            txt = f"tool error: {type(e).__name__}: {e}"
        ctx.log("react", f"{name}({json.dumps(args, ensure_ascii=False)[:100]}) → {txt[:100]}", tool=name)
        scratch.append({"tool": name, "args": args, "obs": txt})
        trace.append({"tool": name, "args": args})
    # forced final
    out = ctx.llm.json(f"{task}_step", sys_p, goal + "\nOBSERVATIONS:\n" + "\n".join(s["obs"][:1500] for s in scratch) + "\nReply now with action=final.",
                       payload={**(payload or {}), "scratch": scratch, "step": max_steps, "goal": goal}, max_tokens=3000)
    fin = (out.get("final") if isinstance(out, dict) else None) or {}
    fin["_trace"] = trace
    return fin
