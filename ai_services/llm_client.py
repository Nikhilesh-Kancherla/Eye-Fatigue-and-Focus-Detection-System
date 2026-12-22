"""Centralized LLM client for communicating with Ollama."""
import re
import ollama
from typing import Optional, List, Dict
from .config import OLLAMA_BASE_URL, OLLAMA_MODEL, MAX_TOKENS, TEMPERATURE


def get_client():
    """Get an Ollama client instance."""
    return ollama.Client(host=OLLAMA_BASE_URL, timeout=180.0)


def _clean_llm_output(response: dict) -> str:
    """Extract clean final response text, stripping Qwen3 <think>...</think> blocks cleanly."""
    msg = response.get("message", {}) or {}
    content = (msg.get("content") or "").strip()

    if "</think>" in content:
        content = content.split("</think>", 1)[-1].strip()
    elif "<think>" in content:
        content = re.sub(r"<think>.*?(?:</think>|$)", "", content, flags=re.DOTALL).strip()

    return content.strip()


def _call_ollama_chat(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    num_ctx: int = 2048,
) -> str:
    client = get_client()
    model = model or OLLAMA_MODEL
    temperature = temperature if temperature is not None else TEMPERATURE
    # Qwen3 counts both reasoning and final answer tokens against num_predict,
    # so keep a generous budget to prevent mid-sentence truncation.
    num_predict = max(max_tokens or MAX_TOKENS, 1400)

    try:
        response = client.chat(
            model=model,
            messages=messages,
            options={
                "temperature": temperature,
                "num_predict": num_predict,
                "num_ctx": num_ctx,
                "num_thread": 8,
                "num_gpu": 0,
            },
            stream=False,
        )
        return _clean_llm_output(response)
    except Exception as e:
        raise ConnectionError(f"Failed to connect to Ollama ({OLLAMA_BASE_URL}): {str(e)}")


def generate_response(
    prompt: str,
    system_prompt: str = "",
    model: str = None,
    temperature: float = None,
    max_tokens: int = None,
    stream: bool = False
) -> str:
    """Generate a response from the LLM."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return _call_ollama_chat(messages, model=model, temperature=temperature, max_tokens=max_tokens)


def chat_with_history(
    messages: List[Dict[str, str]],
    system_prompt: str = "",
    model: str = None,
    temperature: float = None,
    max_tokens: int = None,
) -> str:
    """Chat with conversation history."""
    full_messages = []
    if system_prompt:
        full_messages.append({"role": "system", "content": system_prompt})
    full_messages.extend(messages)
    return _call_ollama_chat(full_messages, model=model, temperature=temperature, max_tokens=max_tokens)


def check_model_available(model: str = None) -> dict:
    """Check if the configured model is available.
    
    Returns:
        Dict with 'available' (bool), 'model' (str), 'details' (dict or error str)
    """
    client = get_client()
    model = model or OLLAMA_MODEL
    try:
        model_info = client.show(model)
        return {
            "available": True,
            "model": model,
            "details": {
                "family": model_info.get("details", {}).get("family", "unknown"),
                "parameter_size": model_info.get("details", {}).get("parameter_size", "unknown"),
                "quantization": model_info.get("details", {}).get("quantization_level", "unknown"),
            }
        }
    except Exception as e:
        return {
            "available": False,
            "model": model,
            "details": str(e)
        }

