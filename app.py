import json
import re

import pandas as pd
import streamlit as st
from groq import Groq
from groq.types.chat.completion_create_params import (
    ResponseFormatResponseFormatJsonObject,
)

client = Groq(api_key=st.secrets["GROQ_API_KEY"])

DISEASE_SCHEMA = {
    "title": "DiseaseInformation",
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "statistics": {
            "type": "object",
            "properties": {
                "recovery_rate": {"type": "string", "pattern": "^\\d+(\\.\\d+)?%$"},
                "mortality_rate": {"type": "string", "pattern": "^\\d+(\\.\\d+)?%$"},
            },
            "required": ["recovery_rate", "mortality_rate"],
            "additionalProperties": False,
        },
        "recovery_options": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
        "medication": {
            "type": "object",
            "additionalProperties": {"type": "string"},
        },
    },
    "name": "DiseaseInformation",
    "required": ["name", "statistics", "recovery_options", "medication"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are a medical research assistant. "
    "Respond ONLY with valid JSON matching the schema exactly. "
    "Do not include markdown, explanations, code fences, or any text outside the JSON object. "
    "If a value is unknown, use an empty string or empty object rather than adding narrative text. "
    "If valid JSON is not possible, return a concise human-readable summary with the requested fields."
)

USER_PROMPT_TEMPLATE = (
    "Provide structured disease information for the disease name: {disease_name}. "
    "Return only valid JSON with the following keys: name, statistics, recovery_options, medication."
)


def extract_section_text(text: str, title: str, end_title: str | None = None) -> str:
    pattern = (
        rf"{re.escape(title)}[:\s]*\n?(.*?)(?={re.escape(end_title)}[:\s]*|$)"
        if end_title
        else rf"{re.escape(title)}[:\s]*\n?(.*)"
    )
    match = re.search(pattern, text, flags=re.I | re.S)
    return match.group(1).strip() if match else ""


def build_dict_from_section(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        clean_line = line.strip().lstrip("-•* ")
        if not clean_line:
            continue
        if ":" in clean_line:
            key, value = clean_line.split(":", 1)
            result[key.strip()] = value.strip()
        else:
            result[clean_line] = ""
    return result


def parse_human_readable_output(output: str) -> dict | None:
    name_match = re.search(r"(?:Disease Name|Name)[:\-]\s*(.+)", output, flags=re.I)
    recovery_rate = re.search(
        r"(?:Recovery Rate|recovery rate)[:\-]?\s*([0-9]+(?:\.[0-9]+)?%?)",
        output,
        flags=re.I,
    )
    mortality_rate = re.search(
        r"(?:Mortality Rate|mortality rate|Death Rate|death rate)[:\-]?\s*([0-9]+(?:\.[0-9]+)?%?)",
        output,
        flags=re.I,
    )

    recovery_options_text = extract_section_text(
        output, "Recovery Options", "Medication"
    )
    medication_text = extract_section_text(output, "Medication")

    if not (
        name_match
        or recovery_rate
        or mortality_rate
        or recovery_options_text
        or medication_text
    ):
        return None

    return {
        "name": name_match.group(1).strip() if name_match else "",
        "statistics": {
            "recovery_rate": recovery_rate.group(1).strip() if recovery_rate else "",
            "mortality_rate": mortality_rate.group(1).strip() if mortality_rate else "",
        },
        "recovery_options": (
            build_dict_from_section(recovery_options_text)
            if recovery_options_text
            else {}
        ),
        "medication": (
            build_dict_from_section(medication_text) if medication_text else {}
        ),
    }


def clean_model_output(output: str) -> str:
    cleaned = output.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    if not cleaned.startswith("{"):
        match = re.search(r"(\{.*\})", cleaned, flags=re.S)
        if match:
            cleaned = match.group(1)

    return cleaned


def parse_percentage(value: str) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.endswith("%"):
        text = text[:-1].strip()
    return float(text)


def extract_stat_value(info: dict, raw_output: str, *names: str) -> str | None:
    """Try multiple locations and key names to find a statistic value.

    Order:
    - info['statistics'][name]
    - info[name]
    - any key in info['statistics'] that contains the name
    - regex scan of raw_output
    """
    if isinstance(info, dict):
        stats = (
            info.get("statistics") if isinstance(info.get("statistics"), dict) else {}
        )
        for name in names:
            if name in stats and stats[name]:
                return stats[name]
            if name in info and info[name]:
                return info[name]

        # fuzzy key match inside statistics
        for k, v in (stats or {}).items():
            for name in names:
                if name.lower() in k.lower() and v:
                    return v

    # regex fallback on the raw model output
    for name in names:
        # look for patterns like 'Recovery Rate: 90%' or '90% recovery rate'
        m = re.search(
            rf"(?:{re.escape(name)}|{re.escape(name.replace('_',' '))})[:\-]?\s*([0-9]+(?:\.[0-9]+)?%?)",
            raw_output,
            flags=re.I,
        )
        if m:
            return m.group(1)

    # common human-readable phrases
    m = re.search(
        r"([0-9]+(?:\.[0-9]+)?%?)\s*(?:recovery rate|mortality rate|death rate)",
        raw_output,
        flags=re.I,
    )
    if m:
        return m.group(1)

    return None


def get_disease_info(disease_name: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(disease_name=disease_name),
        },
    ]

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=messages,
            temperature=0.0,
            max_tokens=1024,
            response_format=ResponseFormatResponseFormatJsonObject(
                type="json_object",
            ),
        )
        return response.choices[0].message.content
    except Exception as error:
        error_text = str(error)
        if "response_format" in error_text.lower():
            try:
                response = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=messages,
                    temperature=0.0,
                    max_tokens=1024,
                )
                return response.choices[0].message.content
            except Exception as fallback_error:
                return json.dumps({"error": str(fallback_error)})
        return json.dumps({"error": error_text})


def display_disease_info(disease_info: str) -> None:
    cleaned_output = clean_model_output(disease_info)
    info = None

    try:
        info = json.loads(cleaned_output)
    except json.JSONDecodeError:
        info = None

    if not info or not isinstance(info, dict) or "statistics" not in info:
        info = parse_human_readable_output(disease_info)

    if not info:
        st.error("Failed to parse the model response.")
        st.code(disease_info, language="json")
        return

    if "error" in info:
        st.error("Model request failed:")
        st.write(info["error"])
        return

    # extract numeric stats with robust fallbacks
    rr_raw = extract_stat_value(
        info, disease_info, "recovery_rate", "recoveryRate", "recovery"
    )
    mr_raw = extract_stat_value(
        info, disease_info, "mortality_rate", "mortalityRate", "mortality", "death_rate"
    )

    recovery_rate = None
    mortality_rate = None
    parse_errors: list[str] = []

    if rr_raw:
        try:
            recovery_rate = parse_percentage(rr_raw)
        except (ValueError, TypeError) as e:
            parse_errors.append(f"recovery_rate parse error: {e}")

    if mr_raw:
        try:
            mortality_rate = parse_percentage(mr_raw)
        except (ValueError, TypeError) as e:
            parse_errors.append(f"mortality_rate parse error: {e}")

    if recovery_rate is None and mortality_rate is None:
        st.error(
            "The returned disease information is missing required numeric values (both rates absent or unparseable)."
        )
        st.write("Parsed object:")
        st.code(json.dumps(info, indent=2), language="json")
        st.write("Raw model output:")
        st.code(disease_info)
        return

    if parse_errors:
        st.warning("Some numeric values could not be parsed:")
        for e in parse_errors:
            st.write("- ", e)

    chart_data = pd.DataFrame(
        {
            "Recovery Rate": [recovery_rate],
            "Mortality Rate": [mortality_rate],
        },
        index=["Rate"],
    )

    st.write(f"## Statistics for {info.get('name', 'Unknown')}")
    st.bar_chart(chart_data)

    st.write("## Recovery Options")
    for option, description in info.get("recovery_options", {}).items():
        st.subheader(option)
        st.write(description)

    st.write("## Medication")
    for i, (option, desc) in enumerate(info.get("medication", {}).items(), 1):
        st.subheader(f"{i}. {option}")
        st.write(desc)


st.title("Disease Information Dashboard")
st.write(
    "Enter a disease name and the model will return structured JSON disease data with statistics, recovery options, and medication."
)

disease_name = st.text_input("Enter the name of the disease:")
if disease_name:
    with st.spinner("Fetching disease information..."):
        disease_info = get_disease_info(disease_name)
    display_disease_info(disease_info)
