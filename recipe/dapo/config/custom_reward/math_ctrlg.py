# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hendrycks_math/utils.py

import re
from typing import Optional
import ctrlg_custom
from collections import Counter

import re
import copy

PATTERNS=[
    r"(?i)Answer\s*:\s*([^\n]+)",
    r"\\boxed\{((?:[^{}]|\\{|\\}|(?:\{(?:[^{}]|\\{|\\}|(?:\{(?:[^{}]|\\{|\\}|(?:\{[^{}]*\}))*\}))*\}))*\})",
]
def extract_pattern(pred: str, pattern: str):
    match = re.findall(pattern, pred)
    # 从pred中extract出一个answerlist，代表所有可能的answer
    if match:
        extracted_answer = match[-1]
        if pattern==r"\\boxed\{((?:[^{}]|\\{|\\}|(?:\{(?:[^{}]|\\{|\\}|(?:\{(?:[^{}]|\\{|\\}|(?:\{[^{}]*\}))*\}))*\}))*\})": extracted_answer=extracted_answer[:-1]
        return extracted_answer.strip("*").strip().strip("*")
    else:
        return ""

SPLIT=[
    "####"
    "\n",
    "Answer:",
]
def extract_split(pred: str, split: str):
    '''
    最后一个换行符之后的部分
    '''
    pred=pred.split(split)[-1]
    return pred.strip("*").strip().strip("*")


def expansion(answer_list: str):
    org_answer_list=copy.deepcopy(answer_list)
    for answer in org_answer_list:
        if "=" in answer:
            answer_list.append(answer.split("=")[-1])
        for choice in ["A", "B", "C", "D", "E", "F"]:
            if f"({choice.upper()})" in answer.upper() or f"{choice.upper()}:" in answer.upper() or f"{choice.upper()}. " in answer.upper(): 
                answer_list.append(f"{choice.upper()}")
                break
    for answer in org_answer_list:
        pattern = r'^(\d+(\.\d+)?)\s+[a-zA-Z]+(?:\s+[a-zA-Z]+)*$'
        if bool(re.match(pattern, answer)): answer_list.append(answer.split(" ")[0])
    for answer in org_answer_list:
        if "\\in" in answer:
            answer_list.append(answer.split("\\in")[-1].strip())
        if "\u2208" in answer:
            answer_list.append(answer.split("\u2208")[-1].strip())
    return answer_list

def extract(pred: str):
    answer_list=[]
    answer_list.append(pred.split("####")[-1].strip())

    for split in SPLIT:
        answer_list.append(extract_split(copy.deepcopy(pred), split=split))
    for pattern in PATTERNS:
        answer_list.append(extract_pattern(copy.deepcopy(pred), pattern=pattern))
    answer_list=expansion(answer_list)
    return answer_list



import re


SUBSTITUTIONS = [
    ("an ", ""),
    # ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
    ("\\left", ""),
    ("\\right", ""),
    ("∶", ":"),
    ("，", ","),
    ("$",  ""),
    ("\\approx", "="),
    ("\\simeq", "="),
    ("\\sim", "="),
    ("^\\prime", "'"),
    ("^{\\prime}", "'"),
    ("\\dfrac", "\\frac"),
    ("\\tfrac", "\\frac"),
    ("^\\circ", ""),
    ("%", ""),
    ("\u221a", "\\sqrt"),
    ("\u221e", "\\infty"),
    ("\u222a", "\\cup"),
]

REMOVED_EXPRESSIONS = [
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    # "ft", #this is dangerous, infty, left will be damaged!
    "hours",
    "km",
    "units",
    "\\ldots",
    "sue",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "childrentickets",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
]



def normalize_final_answer(final_answer: str) -> str:
    """
    Normalize a final answer to a quantitative reasoning question.
    Copied character for character from appendix D of Lewkowycz et al. (2022)
    """
    # final_answer = final_answer.split("=")[-1]
    final_answer=final_answer.strip()
    if final_answer[:2]=="\\(" or final_answer[:2]=='\\[':
        final_answer=final_answer[2:]
    if final_answer[-2:]=='\\)' or final_answer[-2:]=='\\]':
        final_answer=final_answer[:-2]
    
    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expr in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expr, "")
    # Extract answer that is in LaTeX math, is bold,
    # is surrounded by a box, etc.
    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)
    # Normalize shorthand TeX:
    #  \fracab -> \frac{a}{b}
    #  \frac{abc}{bef} -> \frac{abc}{bef}
    #  \fracabc -> \frac{a}{b}c
    #  \sqrta -> \sqrt{a}
    #  \sqrtab -> sqrt{a}b
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")
    # Normalize 100,000 -> 100000
    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")
    if final_answer[:2]=="\\(" or final_answer[:2]=='\\[':
        final_answer=final_answer[2:]
    if final_answer[-2:]=='\\)' or final_answer[-2:]=='\\]':
        final_answer=final_answer[:-2]
    return final_answer.strip()

"""
This logic is largely copied from the Hendrycks' MATH release (math_equivalence), and borrowed from:
- https://github.com/microsoft/ProphetNet/tree/master/CRITIC
- https://github.com/openai/prm800k
- https://github.com/microsoft/ToRA/blob/main/src/eval/grader.py
- https://github.com/deepseek-ai/DeepSeek-Math/blob/main/evaluation/eval/eval_utils.py
"""

import re
import regex
import multiprocessing
from math import isclose
from typing import Union
from collections import defaultdict

from sympy import simplify, N
from sympy.parsing.sympy_parser import parse_expr
from sympy.parsing.latex import parse_latex
# from latex2sympy2 import latex2sympy

# from .parser import choice_answer_clean, strip_string
# from parser import choice_answer_clean


def choice_answer_clean(pred: str):
    pred = pred.strip("\n").rstrip(".").rstrip("/").strip(" ").lstrip(":")
    # Clean the answer based on the dataset
    tmp = re.findall(r"\b(A|B|C|D|E)\b", pred.upper())
    if tmp:
        pred = tmp
    else:
        pred = [pred.strip().strip(".")]
    pred = pred[-1]
    # Remove the period at the end, again!
    pred = pred.rstrip(".").rstrip("/")
    return pred


def parse_digits(num):
    num = regex.sub(",", "", str(num))
    try:
        return float(num)
    except:
        if num.endswith("%"):
            num = num[:-1]
            if num.endswith("\\"):
                num = num[:-1]
            try:
                return float(num) / 100
            except:
                pass
    return None


def is_digit(num):
    # paired with parse_digits
    return parse_digits(num) is not None


def str_to_pmatrix(input_str):
    input_str = input_str.strip()
    matrix_str = re.findall(r"\{.*,.*\}", input_str)
    pmatrix_list = []

    for m in matrix_str:
        m = m.strip("{}")
        pmatrix = r"\begin{pmatrix}" + m.replace(",", "\\") + r"\end{pmatrix}"
        pmatrix_list.append(pmatrix)

    return ", ".join(pmatrix_list)


def math_equal(
    prediction: Union[bool, float, str],
    reference: Union[float, str],
    include_percentage: bool = True,
    is_close: bool = True,
    timeout: bool = False,
) -> bool:
    """
    Exact match of math if and only if:
    1. numerical equal: both can convert to float and are equal
    2. symbolic equal: both can convert to sympy expression and are equal
    """
    # print("Judge:", prediction, reference)
    if prediction is None or reference is None:
        return False
    if str(prediction.strip().lower()) == str(reference.strip().lower()):
        return True
    if (
        reference in ["A", "B", "C", "D", "E"]
        and choice_answer_clean(prediction) == reference
    ):
        return True

    try:  # 1. numerical equal
        if is_digit(prediction) and is_digit(reference):
            prediction = parse_digits(prediction)
            reference = parse_digits(reference)
            # number questions
            if include_percentage:
                gt_result = [reference / 100, reference, reference * 100]
            else:
                gt_result = [reference]
            for item in gt_result:
                try:
                    if is_close:
                        if numeric_equal(prediction, item):
                            return True
                    else:
                        if item == prediction:
                            return True
                except Exception:
                    continue
            return False
    except:
        pass

    if not prediction and prediction not in [0, False]:
        return False
    
    # 2. symbolic equal
    reference = str(reference).strip()
    prediction = str(prediction).strip()

    ## pmatrix (amps)
    if "pmatrix" in prediction and not "pmatrix" in reference:
        reference = str_to_pmatrix(reference)

    ## deal with [], (), {}
    pred_str, ref_str = prediction, reference
    if (
        prediction.startswith("[")
        and prediction.endswith("]")
        and not reference.startswith("(")
    ) or (
        prediction.startswith("(")
        and prediction.endswith(")")
        and not reference.startswith("[")
    ):
        pred_str = pred_str.strip("[]()")
        ref_str = ref_str.strip("[]()")
    for s in ["{", "}", "(", ")"]:
        ref_str = ref_str.replace(s, "")
        pred_str = pred_str.replace(s, "")
    if pred_str.lower() == ref_str.lower():
        return True

    ## [a, b] vs. [c, d], return a==c and b==d
    if (
        regex.match(r"(\(|\[).+(\)|\])", prediction) is not None
        and regex.match(r"(\(|\[).+(\)|\])", reference) is not None
    ):
        pred_parts = prediction[1:-1].split(",")
        ref_parts = reference[1:-1].split(",")
        if len(pred_parts) == len(ref_parts):
            if all(
                [
                    math_equal(
                        pred_parts[i], ref_parts[i], include_percentage, is_close
                    )
                    for i in range(len(pred_parts))
                ]
            ):
                return True
    if (
        (
            prediction.startswith("\\begin{pmatrix}")
            or prediction.startswith("\\begin{bmatrix}")
        )
        and (
            prediction.endswith("\\end{pmatrix}")
            or prediction.endswith("\\end{bmatrix}")
        )
        and (
            reference.startswith("\\begin{pmatrix}")
            or reference.startswith("\\begin{bmatrix}")
        )
        and (
            reference.endswith("\\end{pmatrix}") or reference.endswith("\\end{bmatrix}")
        )
    ):
        pred_lines = [
            line.strip()
            for line in prediction[
                len("\\begin{pmatrix}") : -len("\\end{pmatrix}")
            ].split("\\\\")
            if line.strip()
        ]
        ref_lines = [
            line.strip()
            for line in reference[
                len("\\begin{pmatrix}") : -len("\\end{pmatrix}")
            ].split("\\\\")
            if line.strip()
        ]
        matched = True
        if len(pred_lines) == len(ref_lines):
            for pred_line, ref_line in zip(pred_lines, ref_lines):
                pred_parts = pred_line.split("&")
                ref_parts = ref_line.split("&")
                if len(pred_parts) == len(ref_parts):
                    if not all(
                        [
                            math_equal(
                                pred_parts[i],
                                ref_parts[i],
                                include_percentage,
                                is_close,
                            )
                            for i in range(len(pred_parts))
                        ]
                    ):
                        matched = False
                        break
                else:
                    matched = False
                if not matched:
                    break
        else:
            matched = False
        if matched:
            return True

    if prediction.count("=") == 1 and reference.count("=") == 1:
        pred = prediction.split("=")
        pred = f"{pred[0].strip()} - ({pred[1].strip()})"
        ref = reference.split("=")
        ref = f"{ref[0].strip()} - ({ref[1].strip()})"
        if symbolic_equal(pred, ref) or symbolic_equal(f"-({pred})", ref):
            return True
    elif (
        prediction.count("=") == 1
        and len(prediction.split("=")[0].strip()) <= 2
        and "=" not in reference
    ):
        if math_equal(
            prediction.split("=")[1], reference, include_percentage, is_close
        ):
            return True
    elif (
        reference.count("=") == 1
        and len(reference.split("=")[0].strip()) <= 2
        and "=" not in prediction
    ):
        if math_equal(
            prediction, reference.split("=")[1], include_percentage, is_close
        ):
            return True

    # symbolic equal with sympy
    if timeout:
        if call_with_timeout(symbolic_equal_process, prediction, reference):
            return True
    else:
        if symbolic_equal(prediction, reference):
            return True
    # symbolic == numeric
    try:
        prediction=float(N(parse_latex(prediction)))
        if abs(prediction-float(reference))<=1e-8: True
    except:
        pass
    try:
        reference=float(N(parse_latex(reference)))
        if abs(prediction-reference)<=1e-8: return True
    except:
        pass
    return False


def math_equal_process(param):
    return math_equal(param[-2], param[-1])


def numeric_equal(prediction: float, reference: float):
    # prediction = round(prediction, len(str(reference).split(".")[-1]))
    return isclose(reference, prediction, rel_tol=1e-4)


def symbolic_equal(a, b):
    def _parse(s):
        for f in [parse_latex, parse_expr]:
            try:
                return f(s.replace("\\\\", "\\"))
            except:
                try:
                    return f(s)
                except:
                    pass
        return s

    a = _parse(a)
    b = _parse(b)

    # direct equal
    try:
        if str(a) == str(b) or a == b:
            return True
    except:
        pass

    # simplify equal
    try:
        if a.equals(b) or simplify(a - b) == 0:
            return True
    except:
        pass

    # equation equal
    try:
        if (abs(a.lhs - a.rhs)).equals(abs(b.lhs - b.rhs)):
            return True
    except:
        pass

    try:
        if numeric_equal(float(N(a)), float(N(b))):
            return True
    except:
        pass

    # matrix
    try:
        # if a and b are matrix
        if a.shape == b.shape:
            _a = a.applyfunc(lambda x: round(x, 3))
            _b = b.applyfunc(lambda x: round(x, 3))
            if _a.equals(_b):
                return True
    except:
        pass

    return False


def symbolic_equal_process(a, b, output_queue):
    result = symbolic_equal(a, b)
    output_queue.put(result)


def call_with_timeout(func, *args, timeout=1, **kwargs):
    output_queue = multiprocessing.Queue()
    process_args = args + (output_queue,)
    process = multiprocessing.Process(target=func, args=process_args, kwargs=kwargs)
    process.start()
    process.join(timeout)

    if process.is_alive():
        process.terminate()
        process.join()
        return False

    return output_queue.get()




def extract_answers(output_text):
    """
    Extract all answers after 'Answer:'.
    """
    answers = re.findall(r"Answer:\s*([^\n\r]*)", output_text)
    return [a.strip() for a in answers if a.strip()]

# def has_repeated_same_answer(output_text, threshold):
#     answers = extract_answers(output_text)
#     if not answers:
#         return False
#     counts = Counter(answers)
#     return any(c > threshold for c in counts.values())

def has_consecutive_same_answer(output_text, threshold):
    """
    Stricter: check if the SAME answer appears consecutively.
    """
    answers = extract_answers(output_text)
    num_consecutive = 0
    for i in range(1, len(answers)):
        if answers[i] == answers[i-1]:  # consecutive match
            num_consecutive += 1
            if num_consecutive > threshold:
                return True
    return False

# Cache for compiled keyword patterns (keyed by dict name)
_keyword_patterns = {}


def last_boxed_only_string(string: str) -> Optional[str]:
    """Extract the last LaTeX boxed expression from a string.

    Args:
        string: Input string containing LaTeX code

    Returns:
        The last boxed expression or None if not found
    """
    idx = string.rfind("\\boxed{")
    if idx < 0:
        return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0

    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    return string[idx : right_brace_idx + 1] if right_brace_idx is not None else None


def remove_boxed(s: str) -> str:
    """Remove the LaTeX boxed command from a string.

    Args:
        s: String with format "\\boxed{content}"

    Returns:
        The content inside the boxed command
    """
    left = "\\boxed{"
    assert s[: len(left)] == left, f"box error: {s}"
    assert s[-1] == "}", f"box error: {s}"
    return s[len(left) : -1]



def is_correct_minerva(
    solution_str: str, gt: str, gt_need_extract: bool = False, answer_pattern: str = r"(?i)Answer\s*:\s*([^\n]+)"
) -> tuple[bool, str]:
    """Check if the solution is correct according to Minerva criteria.

    Args:
        solution_str: The solution string to check
        gt: The ground truth answer
        gt_need_extract: Whether the ground truth needs extraction
        answer_pattern: Regex pattern to extract the answer

    Returns:
        Tuple of (is_correct, normalized_prediction)
    """
    # Extract answer from solution
    match = re.findall(answer_pattern, solution_str)
    extracted_answer = match[-1] if match else "[INVALID]"
    pred = normalize_final_answer(extracted_answer)

    # Process ground truth
    if gt_need_extract:
        gt = normalize_final_answer(remove_boxed(last_boxed_only_string(gt)))
    else:
        gt = normalize_final_answer(gt)

    return math_equal(pred, gt), pred


def is_correct_strict_box(
    pred: str, gt: str, pause_tokens_index: Optional[list[int]] = None
) -> tuple[int, Optional[str]]:
    """Check if the prediction is correct using strict boxed answer criteria.

    Args:
        pred: The prediction string
        gt: The ground truth answer
        pause_tokens_index: Indices of pause tokens

    Returns:
        Tuple of (score, extracted_prediction)
    """
    # Extract the relevant part of the prediction
    if pause_tokens_index is not None:
        assert len(pause_tokens_index) == 4
        pred = pred[pause_tokens_index[-1] - 100 :]
    else:
        pred = pred[-100:]

    # Extract and check the boxed answer
    boxed_pred = last_boxed_only_string(pred)
    extracted_pred = remove_boxed(boxed_pred) if boxed_pred is not None else "[INVALID]"
    
    norm_pred = normalize_final_answer(extracted_pred)
    norm_gt = normalize_final_answer(gt)

    return 1 if math_equal(norm_pred, norm_gt) else -1, norm_pred


def verify(
    solution_str: str, answer: str, strict_box_verify: bool = False, pause_tokens_index: Optional[list[int]] = None
) -> bool:
    """Verify if the solution is correct.

    Args:
        solution_str: The solution string to verify
        answer: The ground truth answer
        strict_box_verify: Whether to use strict box verification
        pause_tokens_index: Indices of pause tokens

    Returns:
        True if the solution is correct, False otherwise
    """
    if strict_box_verify:
        correct, pred = is_correct_strict_box(solution_str, answer, pause_tokens_index)
        return correct == 1, pred

    correct, pred = is_correct_minerva(solution_str, answer)
    return correct, pred


def _has_any_keyword(solution_str: str, constraints_dict: dict, consider_cons_type=None) -> bool:
    """Check if any keyword exists in the solution string using compiled regex."""
    solution_str = solution_str.lower()
    global _keyword_patterns
    
    # Create a cache key based on the constraints dict and considered types
    cache_key = (id(constraints_dict), tuple(sorted(consider_cons_type)) if consider_cons_type else None)
    
    if cache_key not in _keyword_patterns:
        # Build keyword list once for this combination
        cons_kw_list = []
        for cons_type, kw_list_list in constraints_dict.items():
            if consider_cons_type is not None and not (cons_type in consider_cons_type):
                # Skip
                continue
            else:
                for kw_list in kw_list_list:
                    kw_list = [kw.lower() for kw in kw_list]
                    cons_kw_list.extend(kw_list)
            
        # Escape special regex characters and create alternation pattern
        escaped_keywords = [re.escape(kw) for kw in cons_kw_list]
        pattern = '|'.join(escaped_keywords)
        _keyword_patterns[cache_key] = re.compile(pattern)
    
    return _keyword_patterns[cache_key].search(solution_str) is not None




def compute_score_original(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info=None,
    ctrlg_dict_name=None,
    ctrlg_reasoning_type_list=None,
) -> float:
    strict_box_verify = True
    pause_tokens_index = None
    """Compute the reward score for a solution.

    Args:
        solution_str: The solution string
        ground_truth: The ground truth answer
        strict_box_verify: Whether to use strict box verification
        pause_tokens_index: Indices of pause tokens

    Returns:
        Reward score (1.0 for correct, -1.0 for incorrect)
    """
    # Limit solution length for efficiency
    use_solution_str = solution_str[-300:]  # The longest answer in MATH-500 has 159 characters

    # Verify the solution
    correct, pred = verify(use_solution_str, ground_truth, strict_box_verify, pause_tokens_index)

    reward = 1.0 if correct else -1.0
    acc = correct

    # if has_consecutive_same_answer(use_solution_str, 3):
    #     reward = -1.5  # Penalty for repeating the same answer consecutively
    #     acc = False  # Mark as incorrect if repeating answers
    #     pred = "[REPEATED_ANSWERS]"

    return {
        "score": reward,
        "acc": acc,
        "pred": pred,
    }

def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info=None,
    ctrlg_dict_name=None,
    ctrlg_reasoning_type_list=None,
) -> float:
    strict_box_verify = True
    pause_tokens_index = None
    """Compute the reward score for a solution.

    Args:
        solution_str: The solution string
        ground_truth: The ground truth answer
        strict_box_verify: Whether to use strict box verification
        pause_tokens_index: Indices of pause tokens
        ctrlg_dict_name: Name of the constraints dictionary to use (e.g., "CONSTRAINTS_DICT_V1")
        ctrlg_reasoning_type_list: List of reasoning types to consider

    Returns:
        Reward score (1.0 for correct, -1.0 for incorrect)
    """

    assert ctrlg_dict_name is not None, "ERROR: ctrlg_dict_name must be provided for custom reward math_ctrlg.py"

    # Limit solution length for efficiency
    use_solution_str = solution_str[-300:]  # The longest answer in MATH-500 has 159 characters

    # Verify the solution
    correct, pred = verify(use_solution_str, ground_truth, strict_box_verify, pause_tokens_index)

    reward = 1.0 if correct else -1.0
    acc = correct
    
    # if has_consecutive_same_answer(use_solution_str, 3):
    #     reward = -1.5  # Penalty for repeating the same answer consecutively
    #     acc = False  # Mark as incorrect if repeating answers
    #     pred = "[REPEATED_ANSWERS]"

    # Custom reward - optimized keyword check
    if reward == 1 and ctrlg_dict_name is not None:  # Only add constraints bonus for correct answers
        try:
            # Dynamically load the constraints dictionary from ctrlg_custom
            constraints_dict = getattr(ctrlg_custom, ctrlg_dict_name)
            
            # Use provided reasoning types or default ones
            consider_cons_type = ctrlg_reasoning_type_list or constraints_dict.keys()
            
            if _has_any_keyword(solution_str, constraints_dict, consider_cons_type):
                reward += 1.0
        except AttributeError:
            # If the dictionary name doesn't exist, raise an error
            raise AttributeError(f"Constraints dictionary '{ctrlg_dict_name}' not found in ctrlg_custom module")
        except (TypeError, ValueError) as e:
            # Handle data/type issues more gracefully
            print(f"⚠️  Warning: Data type or value error while processing constraints - {e}. "
                  f"Check that constraint dictionary '{ctrlg_dict_name}' has the expected structure "
                  f"and reasoning types are valid. Continuing without constraint bonus.")
            # Continue without bonus
        except Exception as e:
            # Handle any other unexpected errors
            print(f"🚨 Unexpected error during constraint checking - {e}. "
                  f"This might indicate an issue with regex compilation, memory, or other system-level problems. "
                  f"Continuing without constraint bonus for safety.")
            # Continue without bonus
    
    return {
        "score": reward,
        "acc": acc,
        "pred": pred,
    }
