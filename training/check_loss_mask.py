"""Multi-turn Assistant-only Loss Mask builder and strict unit verifier.

Ensures that system prompts, user prompts, and tool observation turns always receive
label = -100, while every assistant turn (including its closing <|im_end|> EOS token)
receives supervised CrossEntropy loss.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

IGNORE_INDEX = -100
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_PATTERN_FIELD_RE = re.compile(r'"pattern"\s*:\s*"([^"]*)"')


class SimpleTokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ...

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        ...


class MockChatMLTokenizer:
    """Lightweight deterministic ChatML tokenizer for local CI without HF weights."""

    SPECIALS = ("<|im_start|>", "<|im_end|>")

    def __init__(self) -> None:
        self._tok2id: Dict[str, int] = {"<|im_start|>": 1, "<|im_end|>": 2, "\n": 3}
        self._id2tok: Dict[int, str] = {v: k for k, v in self._tok2id.items()}

    def _split(self, text: str) -> List[str]:
        tokens: List[str] = []
        i = 0
        n = len(text)
        while i < n:
            matched_special = False
            for sp in self.SPECIALS:
                if text.startswith(sp, i):
                    tokens.append(sp)
                    i += len(sp)
                    matched_special = True
                    break
            if matched_special:
                continue
            if text[i] == "\n":
                tokens.append("\n")
                i += 1
                continue
            j = i + 1
            while j < n and text[j] not in {" ", "\n"} and not any(text.startswith(sp, j) for sp in self.SPECIALS):
                j += 1
            if j < n and text[j] == " ":
                j += 1
            tokens.append(text[i:j])
            i = j
        return tokens

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = []
        for tok in self._split(text):
            if tok not in self._tok2id:
                new_id = len(self._tok2id) + 1
                self._tok2id[tok] = new_id
                self._id2tok[new_id] = tok
            ids.append(self._tok2id[tok])
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out = []
        for idx in ids:
            tok = self._id2tok.get(idx, "<unk>")
            if skip_special_tokens and tok in self.SPECIALS:
                continue
            out.append(tok)
        return "".join(out)


@dataclass
class TokenizedTurnSpan:
    role: str
    start_idx: int
    end_idx: int
    supervised_start_idx: int
    supervised_end_idx: int
    masked_reason: str = ""


def _assistant_turn_hygiene_mask_reason(
    messages: Sequence[Dict[str, str]],
    turn_idx: int,
    max_search_code_pipes: Optional[int],
    mask_unverified_finish: bool,
) -> str:
    """Return a non-empty reason if an assistant turn carries a known teacher-distillation artifact."""
    if max_search_code_pipes is None and not mask_unverified_finish:
        return ""
    content = messages[turn_idx].get("content", "")
    tool_name = ""
    tool_args: Dict[str, object] = {}
    m = _TOOL_CALL_BLOCK_RE.search(content)
    if m:
        try:
            payload = json.loads(m.group(1))
            if isinstance(payload, dict):
                tool_name = str(payload.get("name", ""))
                args_obj = payload.get("arguments", {})
                if isinstance(args_obj, dict):
                    tool_args = args_obj
        except json.JSONDecodeError:
            pass

    if max_search_code_pipes is not None and (tool_name == "search_code" or '"search_code"' in content):
        pattern = str(tool_args.get("pattern", ""))
        if not pattern:
            mp = _PATTERN_FIELD_RE.search(content)
            if mp:
                pattern = mp.group(1)
        if pattern.count("|") > max_search_code_pipes:
            return "pipe_regex_search"

    if mask_unverified_finish and (tool_name == "finish" or '"finish"' in content):
        prev_is_all_passed = (
            turn_idx > 0
            and messages[turn_idx - 1].get("role") == "tool"
            and "Pytest status: ALL PASSED" in messages[turn_idx - 1].get("content", "")
        )
        if not prev_is_all_passed:
            return "unverified_finish"

    return ""


def build_qwen_chat_loss_mask(
    messages: Sequence[Dict[str, str]],
    tokenizer: SimpleTokenizer,
    max_search_code_pipes: Optional[int] = None,
    mask_unverified_finish: bool = False,
) -> Tuple[List[int], List[int], List[TokenizedTurnSpan]]:
    """Build Qwen2.5 ChatML input_ids and assistant-only labels (-100 elsewhere).

    Format per message:
        <|im_start|>{role}\n{content}<|im_end|>\n
    For role == "assistant":
        - Header `<|im_start|>assistant\n` is masked (-100)
        - Body `{content}<|im_end|>` is supervised (label == token_id), unless
          explicitly masked by turn-level teacher-artifact hygiene filters
        - Trailing `\n` after `<|im_end|>` is masked (-100)
    For all other roles (system / user / tool):
        - Every token is masked (-100).
    """
    input_ids: List[int] = []
    labels: List[int] = []
    spans: List[TokenizedTurnSpan] = []

    for idx, msg in enumerate(messages):
        role = msg["role"]
        # Align with Qwen2.5 official chat template & OpenAI wire format:
        # tool observations are wrapped in <tool_response> inside a `user` turn,
        # ensuring 100% train-inference template consistency while keeping span.role="tool".
        wire_role = "user" if role == "tool" else role
        content = msg["content"]
        header_ids = tokenizer.encode(f"<|im_start|>{wire_role}\n", add_special_tokens=False)
        body_ids = tokenizer.encode(f"{content}<|im_end|>", add_special_tokens=False)
        newline_ids = tokenizer.encode("\n", add_special_tokens=False)

        masked_reason = ""
        if role == "assistant":
            masked_reason = _assistant_turn_hygiene_mask_reason(
                messages=messages,
                turn_idx=idx,
                max_search_code_pipes=max_search_code_pipes,
                mask_unverified_finish=mask_unverified_finish,
            )

        turn_start = len(input_ids)
        input_ids.extend(header_ids)
        labels.extend([IGNORE_INDEX] * len(header_ids))

        sup_start = len(input_ids)
        input_ids.extend(body_ids)
        if role == "assistant" and not masked_reason:
            labels.extend(body_ids)
            sup_end = len(input_ids)
        else:
            labels.extend([IGNORE_INDEX] * len(body_ids))
            sup_end = sup_start

        input_ids.extend(newline_ids)
        labels.extend([IGNORE_INDEX] * len(newline_ids))
        turn_end = len(input_ids)

        spans.append(
            TokenizedTurnSpan(
                role=role,
                start_idx=turn_start,
                end_idx=turn_end,
                supervised_start_idx=sup_start,
                supervised_end_idx=sup_end,
                masked_reason=masked_reason,
            )
        )

    return input_ids, labels, spans


def verify_assistant_only_mask(
    input_ids: Sequence[int],
    labels: Sequence[int],
    spans: Sequence[TokenizedTurnSpan],
    tokenizer: SimpleTokenizer,
) -> None:
    """Assert strict multi-turn assistant-only masking invariants."""
    assert len(input_ids) == len(labels), "input_ids and labels must have equal length"
    assistant_turns = [s for s in spans if s.role == "assistant"]
    assert len(assistant_turns) > 0, "Conversation must contain at least one assistant turn"

    eos_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)

    for span in spans:
        if span.role != "assistant":
            non_masked = [lb for lb in labels[span.start_idx : span.end_idx] if lb != IGNORE_INDEX]
            assert not non_masked, f"Leaked supervised tokens in non-assistant role '{span.role}'!"
        elif span.masked_reason:
            non_masked = [lb for lb in labels[span.start_idx : span.end_idx] if lb != IGNORE_INDEX]
            assert not non_masked, f"Hygiene-masked assistant turn ({span.masked_reason}) leaked supervised tokens!"
        else:
            # Header before body must be masked.
            assert all(lb == IGNORE_INDEX for lb in labels[span.start_idx : span.supervised_start_idx]), (
                "Assistant header tokens must be masked!"
            )
            # Body + closing <|im_end|> must match input_ids exactly.
            body_inputs = list(input_ids[span.supervised_start_idx : span.supervised_end_idx])
            body_labels = list(labels[span.supervised_start_idx : span.supervised_end_idx])
            assert body_labels == body_inputs, "Assistant response tokens must be supervised!"
            if eos_ids:
                assert body_labels[-len(eos_ids) :] == eos_ids, "Assistant <|im_end|> EOS token was masked out!"
            # Trailing newline after EOS must be masked.
            assert all(lb == IGNORE_INDEX for lb in labels[span.supervised_end_idx : span.end_idx]), (
                "Trailing newline after <|im_end|> should be masked!"
            )

    supervised_count = sum(1 for lb in labels if lb != IGNORE_INDEX)
    assert 0 < supervised_count < len(labels), "Expected a strict subset of tokens to be supervised"


def sample_multiturn_messages() -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": "You are a code fixing agent."},
        {"role": "user", "content": "Fix failing test test_clamp_upper."},
        {
            "role": "assistant",
            "content": '<think>Read evaluator.py first.</think>\n<tool_call>{"name": "read_file", "arguments": {"path": "src/evaluator.py"}}</tool_call>',
        },
        {
            "role": "tool",
            "content": "<tool_response>\n[tool: read_file]\n1 | def clamp(x, lo, hi): return hi if x < hi else x\n</tool_response>",
        },
        {
            "role": "assistant",
            "content": '<think>Fix comparison operator.</think>\n<tool_call>{"name": "finish", "arguments": {"summary": "Fixed boundary"}}</tool_call>',
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify multi-turn assistant-only loss mask alignment.")
    parser.add_argument("--model", default="", help="Optional HF model/tokenizer name (defaults to local mock tokenizer).")
    args = parser.parse_args()

    if args.model:
        from transformers import AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        tok_label = args.model
    else:
        tokenizer = MockChatMLTokenizer()
        tok_label = "MockChatMLTokenizer"

    messages = sample_multiturn_messages()
    input_ids, labels, spans = build_qwen_chat_loss_mask(messages, tokenizer)
    verify_assistant_only_mask(input_ids, labels, spans, tokenizer)

    sup_count = sum(1 for lb in labels if lb != IGNORE_INDEX)
    print(f"[PASS] Multi-turn loss mask verified with {tok_label}")
    print(f"Total tokens: {len(input_ids)} | Supervised (assistant) tokens: {sup_count} | Masked: {len(input_ids) - sup_count}")
    for i, sp in enumerate(spans):
        sup_n = sum(1 for lb in labels[sp.start_idx : sp.end_idx] if lb != IGNORE_INDEX)
        tot_n = sp.end_idx - sp.start_idx
        print(f"  Turn {i} [{sp.role:9s}]: {sup_n:4d} / {tot_n:4d} tokens supervised")


if __name__ == "__main__":
    main()
