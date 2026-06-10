"""Gradio UI mounted inside the FastAPI application."""

from __future__ import annotations

import gradio as gr

from .predict import get_prediction_service


def _predict_from_ui(
    age: int,
    job: str,
    marital: str,
    education: str,
    default: str,
    balance: float,
    housing: str,
    loan: str,
    contact: str,
    day: int,
    month: str,
    campaign: int,
    pdays: int,
    previous: int,
    poutcome: str,
) -> tuple[float, str, int, str]:
    payload = {
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": day,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome,
    }
    result = get_prediction_service().predict(payload)
    return (
        round(result["positive_probability"], 4),
        result["predicted_label"],
        result["predicted_class"],
        result["explanation"],
    )


def create_gradio_app() -> gr.Blocks:
    """Create a compact manual testing UI."""
    with gr.Blocks(title="Bank Marketing Prediction") as demo:
        gr.Markdown("# Bank Marketing Conversion Prediction")
        gr.Markdown("Modelo operacional sem `duration`, usando threshold ajustado por F1.")
        with gr.Row():
            with gr.Column():
                age = gr.Number(label="Age", value=41, precision=0)
                job = gr.Dropdown(
                    label="Job",
                    choices=[
                        "admin.",
                        "blue-collar",
                        "entrepreneur",
                        "housemaid",
                        "management",
                        "retired",
                        "self-employed",
                        "services",
                        "student",
                        "technician",
                        "unemployed",
                        "unknown",
                    ],
                    value="technician",
                )
                marital = gr.Dropdown(label="Marital", choices=["single", "married", "divorced"], value="married")
                education = gr.Dropdown(
                    label="Education",
                    choices=["primary", "secondary", "tertiary", "unknown"],
                    value="secondary",
                )
                default = gr.Radio(label="Default", choices=["no", "yes"], value="no")
                balance = gr.Number(label="Balance", value=1270)
                housing = gr.Radio(label="Housing", choices=["no", "yes"], value="yes")
                loan = gr.Radio(label="Loan", choices=["no", "yes"], value="no")
            with gr.Column():
                contact = gr.Dropdown(label="Contact", choices=["cellular", "telephone", "unknown"], value="cellular")
                day = gr.Number(label="Day", value=5, precision=0)
                month = gr.Dropdown(
                    label="Month",
                    choices=["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
                    value="may",
                )
                campaign = gr.Number(label="Campaign", value=1, precision=0)
                pdays = gr.Number(label="Pdays", value=-1, precision=0)
                previous = gr.Number(label="Previous", value=0, precision=0)
                poutcome = gr.Dropdown(
                    label="Poutcome",
                    choices=["failure", "other", "success", "unknown"],
                    value="unknown",
                )
                predict_button = gr.Button("Predict", variant="primary")
        with gr.Row():
            probability = gr.Number(label="Positive probability")
            label = gr.Textbox(label="Predicted label")
            predicted_class = gr.Number(label="Predicted class")
        explanation = gr.Textbox(label="Explanation", lines=3)

        predict_button.click(
            fn=_predict_from_ui,
            inputs=[
                age,
                job,
                marital,
                education,
                default,
                balance,
                housing,
                loan,
                contact,
                day,
                month,
                campaign,
                pdays,
                previous,
                poutcome,
            ],
            outputs=[probability, label, predicted_class, explanation],
        )
    return demo

