#!/usr/bin/env python3
"""
Basit LLM ajan döngüsü
======================
- Modelden her adımda KESİN bir JSON nesnesi ister.
- JSON bozuksa veya şemaya uymuyorsa hatayı modele geri bildirip tekrar dener.
- Ağ / API hatalarında (429, 5xx, zaman aşımı) üstel bekleme ile yeniden dener.
- Model bir "araç" (tool) çağırabilir; sonuç modele geri verilir ve döngü sürer.
- Model "final" dediğinde döngü biter.

Bağımlılık yok (sadece standart kütüphane).

Kullanım:
    export ANTHROPIC_API_KEY=...
    python json_agent.py "17 * 23 kaç eder, sonra sonuca 100 ekle"

    # API anahtarı olmadan denemek için sahte model:
    python json_agent.py --mock "17 * 23 + 100"
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import operator
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Callable

# ----------------------------------------------------------------------------
# Ayarlar
# ----------------------------------------------------------------------------
API_URL = "https://api.anthropic.com/v1/messages"
MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
MAX_STEPS = 8          # ajanın en fazla kaç adım atacağı
MAX_FORMAT_RETRIES = 3  # bozuk JSON için adım başına tekrar sayısı
MAX_API_RETRIES = 4     # ağ/API hatası için tekrar sayısı


class LLMFormatError(Exception):
    """Model çıktısı geçerli JSON değil veya şemaya uymuyor."""


class APIError(Exception):
    """Tekrar denenebilir API hatası."""


# ----------------------------------------------------------------------------
# Araçlar (tools)
# ----------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    """eval() kullanmadan güvenli aritmetik."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Desteklenmeyen ifade")


def tool_calculator(expression: str) -> str:
    return str(_safe_eval(ast.parse(expression, mode="eval")))


def tool_current_time() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


TOOLS: dict[str, dict[str, Any]] = {
    "calculator": {
        "fn": tool_calculator,
        "description": "Aritmetik ifade hesaplar. args: {\"expression\": \"2*(3+4)\"}",
    },
    "current_time": {
        "fn": tool_current_time,
        "description": "Şu anki yerel saati döndürür. args: {}",
    },
}

# ----------------------------------------------------------------------------
# Sistem istemi ve şema
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = f"""Sen adım adım çalışan bir ajansın.
HER yanıtın YALNIZCA tek bir JSON nesnesi olmalı. Markdown, açıklama veya kod bloğu yazma.

Şema:
{{
  "thought": "<kısa düşünce, string>",
  "action": "<araç adı ya da 'final'>",
  "args": {{ ... araç argümanları, final için {{}} ... }},
  "answer": "<yalnızca action='final' ise doldur, aksi halde null>"
}}

Kullanılabilir araçlar:
""" + "\n".join(f"- {name}: {t['description']}" for name, t in TOOLS.items())


def extract_json(text: str) -> dict:
    """Model çıktısından JSON nesnesini çıkarır (```json``` bloklarını da tolere eder)."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise LLMFormatError("Yanıtta JSON nesnesi bulunamadı.")
        text = text[start:end + 1]
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMFormatError(f"Geçersiz JSON: {e}") from e
    if not isinstance(data, dict):
        raise LLMFormatError("JSON kökü bir nesne olmalı.")
    return data


def validate(data: dict) -> dict:
    """Basit şema doğrulaması."""
    for key, typ in (("thought", str), ("action", str), ("args", dict)):
        if not isinstance(data.get(key), typ):
            raise LLMFormatError(f"'{key}' alanı eksik ya da {typ.__name__} değil.")
    action = data["action"]
    if action == "final":
        if not isinstance(data.get("answer"), str) or not data["answer"].strip():
            raise LLMFormatError("action='final' iken 'answer' dolu bir string olmalı.")
    elif action not in TOOLS:
        raise LLMFormatError(
            f"Bilinmeyen action '{action}'. Geçerli: {', '.join(TOOLS)} veya 'final'."
        )
    return data


# ----------------------------------------------------------------------------
# LLM istemcileri
# ----------------------------------------------------------------------------
def call_anthropic(messages: list[dict]) -> str:
    """Anthropic Messages API'yi çağırır; tekrar denenebilir hatalarda APIError fırlatır."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        sys.exit("ANTHROPIC_API_KEY tanımlı değil (ya da --mock kullanın).")
    body = json.dumps({
        "model": MODEL,
        "max_tokens": 1024,
        "system": SYSTEM_PROMPT,
        "messages": messages,
    }).encode()
    req = urllib.request.Request(API_URL, data=body, method="POST", headers={
        "content-type": "application/json",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    })
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        if e.code == 429 or e.code >= 500:
            raise APIError(f"HTTP {e.code}: {detail}") from e
        raise RuntimeError(f"Kalıcı API hatası HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError) as e:
        raise APIError(f"Ağ hatası: {e}") from e
    return "".join(b.get("text", "") for b in payload.get("content", []))


def make_mock_llm() -> Callable[[list[dict]], str]:
    """API'siz test için senaryolu sahte model. İlk yanıtı kasıtlı olarak bozuk."""
    script = iter([
        "Tabii! İşte cevabım: {thought: hesaplayayım}",               # bozuk JSON
        '{"thought": "Önce çarpımı hesaplayayım", "action": "calculator",'
        ' "args": {"expression": "17 * 23"}, "answer": null}',
        '```json\n{"thought": "100 ekleyeyim", "action": "calculator",'
        ' "args": {"expression": "391 + 100"}, "answer": null}\n```',
        '{"thought": "Bitti", "action": "final", "args": {}, "answer": "Sonuç 491."}',
    ])
    return lambda messages: next(script)


# ----------------------------------------------------------------------------
# Tekrar deneme yardımcıları
# ----------------------------------------------------------------------------
def call_with_backoff(llm: Callable[[list[dict]], str], messages: list[dict]) -> str:
    for attempt in range(MAX_API_RETRIES + 1):
        try:
            return llm(messages)
        except APIError as e:
            if attempt == MAX_API_RETRIES:
                raise
            wait = min(2 ** attempt, 30) + random.uniform(0, 0.5)
            log(f"  ⚠ API hatası ({e}); {wait:.1f} sn sonra tekrar deneniyor...")
            time.sleep(wait)
    raise AssertionError("ulaşılamaz")


def get_valid_step(llm: Callable[[list[dict]], str], messages: list[dict]) -> dict:
    """Geçerli bir JSON adımı alana kadar (en fazla MAX_FORMAT_RETRIES) dener.

    Bozuk yanıtlar konuşma geçmişine eklenmez; bunun yerine geçici bir
    düzeltme turu oluşturulur, böylece geçmiş temiz kalır.
    """
    attempt_msgs = list(messages)
    for attempt in range(MAX_FORMAT_RETRIES + 1):
        raw = call_with_backoff(llm, attempt_msgs)
        try:
            step = validate(extract_json(raw))
            # Geçmişe modelin "temiz" JSON'unu yaz.
            messages.append({"role": "assistant", "content": json.dumps(step, ensure_ascii=False)})
            return step
        except LLMFormatError as e:
            log(f"  ✗ Format hatası (deneme {attempt + 1}): {e}")
            attempt_msgs = attempt_msgs + [
                {"role": "assistant", "content": raw or "(boş yanıt)"},
                {"role": "user", "content": (
                    f"Yanıtın geçersizdi: {e}\n"
                    "Lütfen YALNIZCA şemaya uyan tek bir JSON nesnesi döndür."
                )},
            ]
    raise LLMFormatError(f"{MAX_FORMAT_RETRIES + 1} denemede geçerli JSON alınamadı.")


# ----------------------------------------------------------------------------
# Ajan döngüsü
# ----------------------------------------------------------------------------
def log(msg: str) -> None:
    print(msg, file=sys.stderr)


def run_agent(task: str, llm: Callable[[list[dict]], str]) -> str:
    messages: list[dict] = [{"role": "user", "content": f"Görev: {task}"}]

    for step_no in range(1, MAX_STEPS + 1):
        log(f"\n— Adım {step_no} —")
        step = get_valid_step(llm, messages)
        log(f"  💭 {step['thought']}")

        if step["action"] == "final":
            return step["answer"]

        name, args = step["action"], step["args"]
        log(f"  🔧 {name}({args})")
        try:
            result = TOOLS[name]["fn"](**args)
            observation = {"tool": name, "ok": True, "result": result}
        except Exception as e:  # araç hatası da modele gözlem olarak döner
            observation = {"tool": name, "ok": False, "error": f"{type(e).__name__}: {e}"}
        log(f"  👀 {observation}")

        messages.append({
            "role": "user",
            "content": "Araç sonucu: " + json.dumps(observation, ensure_ascii=False),
        })

    raise RuntimeError(f"{MAX_STEPS} adımda sonuca ulaşılamadı.")


def main() -> None:
    parser = argparse.ArgumentParser(description="JSON zorlayan basit LLM ajanı")
    parser.add_argument("task", help="Ajana verilecek görev")
    parser.add_argument("--mock", action="store_true", help="API yerine sahte model kullan")
    args = parser.parse_args()

    llm = make_mock_llm() if args.mock else call_anthropic
    try:
        answer = run_agent(args.task, llm)
    except (LLMFormatError, APIError, RuntimeError) as e:
        sys.exit(f"\n❌ Ajan başarısız: {e}")
    print(f"\n✅ Cevap: {answer}")


if __name__ == "__main__":
    main()
