"""Prompt templates and answer parsing of the two online benchmarks, copied byte for byte (indentation and trailing spaces
included) from the evaluation scripts FluxMem released for Qwen2.5-VL (evaluation/ovobench/ovobench.py and
evaluation/streamingbench/streamingbench.py, which embed the official OVO-Bench / StreamingBench templates), so that our
baseline rows and the published FluxMem numbers see identical prompts. Scoring rules are the official ones (OVO: gold letter
contained in the response; StreamingBench: extracted letter equals the gold letter)."""

from __future__ import annotations

import re
from typing import List, Optional


# ------------------------------------------------------------------------------------------ OVO-Bench
def ovo_build_prompt(task: str, question: Optional[str], options: Optional[List[str]], anno: Optional[dict], index: Optional[int]) -> str:
    if task in ["EPM", "ASI", "HLD", "STU", "OJR", "ATR", "ACR", "OCR", "FPD"]:
        formatted_options = '; '.join(f'{chr(65 + i)}. {option}' for i, option in enumerate(options)) + ';'
        prompt = f"""
            Question: {question}
            Options:
            {formatted_options}
            Respond only with the letter corresponding to your chosen option (e.g., A, B, C). 
            Do not include any additional text or explanation in your response.
        """
    elif task == "REC":
        activity = anno["activity"]
        question = "How many times did they " + activity + "?"
        prompt = f""" 
            You're watching a video in which people may perform a certain type of action repetively. 
            The person performing this kind of action are referred to as 'they' in the following statement.
            You're task is to count how many times have different people in the video perform this kind of action in total.
            One complete motion counts as one. 
            Now, answer the following question: {question}
            Provide your answer as a single number (e.g., 0, 1, 2, 3…) indicating the total count.
            Do not include any additional text or explanation in your response.
        """
    elif task == "SSR":
        step = anno["test_info"][index]["step"]
        prompt = f"""
            You're watching a tutorial video which contain a sequential of steps. 
            The following is one step from the whole procedures: 
            {step}
            Your task is to determine if the man or woman in the video is currently performing this step.
            Answer only with "Yes" or "No".
            Do not include any additional text or explanation in your response.
        """
    elif task == "CRR":
        question = anno["question"]
        prompt = f"""
            You're responsible of answering questions based on the video content. 
            The following question are relevant to the latest frames, i.e. the end of the video.
            {question}
            Decide whether existing visual content, especially latest frames, i.e. frames that near the end of the video, provide enough information for answering the question.
            Answer only with "Yes" or "No".
            Do not include any additional text or explanation in your response.
        """
    else:
        raise ValueError(f"unknown OVO-Bench task {task}")
    return prompt


def ovo_score_mc(response: Optional[str], gold_letter: str) -> int:
    """Official rule: the gold letter appears in the response."""
    if response is None:
        return 0
    return int(gold_letter in response)


def ovo_score_rec(response: Optional[str], count) -> int:
    if response is None:
        return 0
    digits = "".join(re.findall(r"\d+", response))
    return int(digits == str(count))


def ovo_score_yes_no(response: Optional[str], type_flag: int) -> int:
    """SSR / CRR: type 0 -> "No", type 1 -> "Yes"; a bare 'N' / 'Y' also counts."""
    if response is None:
        return 0
    if (response == "N" and type_flag == 0) or (response == "Y" and type_flag == 1):
        return 1
    gt = "No" if type_flag == 0 else "Yes"
    return int(gt in response)


# ------------------------------------------------------------------------------------------ StreamingBench
SB_PROMPT_TEMPLATE = """You are an advanced video question-answering AI assistant. You have been provided with some frames from the video and a multiple-choice question related to the video. Your task is to carefully analyze the video and provide the best answer to question, choosing from the four options provided. Respond with only the letter (A, B, C, or D) of the correct option.

Question: {question}

Options:
{options}

The best option is:"""

SB_PROMPT_TEMPLATE_WITHOUT_OPTIONS = """You are an advanced video question-answering AI assistant. You have been provided with a video and a question related to the video. Your task is to carefully analyze the video and provide the answer to the question.

Question: {question}

Answer:"""


def sb_format_prompt(question: str, options_str) -> str:
    import pandas as pd
    if options_str is None or (isinstance(options_str, float) and pd.isna(options_str)) or options_str == "nan" or not str(options_str):
        return SB_PROMPT_TEMPLATE_WITHOUT_OPTIONS.format(question=question)
    try:
        options_list = eval(options_str)  # noqa: S307 - the official loader does the same on its own CSV
    except Exception:
        options_list = str(options_str).split("\n")
    formatted = []
    for i, opt in enumerate(options_list):
        letter = chr(65 + i)
        opt = str(opt)
        formatted.append(opt if opt.startswith(f"{letter}.") else f"{letter}. {opt}")
    return SB_PROMPT_TEMPLATE.format(question=question, options="\n".join(formatted))


def sb_extract_answer(response: str) -> str:
    response = (response or "").strip()
    patterns = [r"option\s*([A-D])", r"([A-D])\s*is\s*the\s*best", r"answer\s*is\s*([A-D])", r"([A-D])\s*\)", r"^([A-D])$",
                r"option is\s*([A-D])", r"\(([A-D])\)"]
    for pattern in patterns:
        m = re.search(pattern, response, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    m = re.search(r"[A-D]", response)
    return m.group(0) if m else ""


def sb_time_to_seconds(time_str: str) -> int:
    parts = str(time_str).split(":")
    if len(parts) == 2:
        m, s = map(int, parts)
        return m * 60 + s
    if len(parts) == 3:
        h, m, s = map(int, parts)
        return h * 3600 + m * 60 + s
    raise ValueError(f"Invalid time format: {time_str}")
