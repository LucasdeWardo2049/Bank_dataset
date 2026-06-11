"""Gradio UI mounted inside the FastAPI application."""

from __future__ import annotations

from dataclasses import dataclass

import gradio as gr

from .inference import get_prediction_service, reload_prediction_service


JOB_CHOICES = ("admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed", "services", "student", "technician", "unemployed", "unknown")
MONTH_CHOICES = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
CUSTOMER_FIELD_NAMES = ("age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact", "day", "month", "campaign", "pdays", "previous", "poutcome")


@dataclass(frozen=True)
class UiInputs:
    """Ordered Gradio inputs used by the prediction button."""

    components: list[gr.components.Component]
    button: gr.Button


@dataclass(frozen=True)
class UiOutputs:
    """Ordered Gradio outputs returned by the prediction button."""

    components: list[gr.components.Component]


def ui_payload_from_values(customer_values: tuple[object, ...]) -> dict[str, object]:
    """Map ordered UI values to the API payload shape."""
    if len(customer_values) == len(CUSTOMER_FIELD_NAMES):
        return dict(zip(CUSTOMER_FIELD_NAMES, customer_values))
    raise ValueError(
        f"Invalid UI payload length: got {len(customer_values)} values. "
        f"Expected {len(CUSTOMER_FIELD_NAMES)} values for {CUSTOMER_FIELD_NAMES}."
    )


def predict_from_ui(*customer_values: object) -> tuple[float, str, int, str]:
    """Run prediction from ordered Gradio input values."""
    result = get_prediction_service().predict(ui_payload_from_values(customer_values))
    return (
        round(result["positive_probability"], 4),
        result["predicted_label"],
        result["predicted_class"],
        result["explanation"],
    )


def model_status_text(reload_artifact: bool = False) -> str:
    """Return the model currently loaded by the API process."""
    service = reload_prediction_service() if reload_artifact else get_prediction_service()
    health = service.health()
    return (
        f"Modelo carregado: {health['model_name']} | "
        f"Threshold: {health['threshold']:.3f} | "
        f"Features: {health['feature_count']} | "
        f"Artefato: {health['artifact_path']}"
    )


def reload_model_from_ui() -> str:
    """Reload the joblib artifact and return its status for the UI."""
    return model_status_text(reload_artifact=True)


def create_profile_inputs() -> list[gr.components.Component]:
    """Create demographic and account fields."""
    return [
        gr.Number(label="Age", value=41, precision=0),
        gr.Dropdown(label="Job", choices=list(JOB_CHOICES), value="technician"),
        gr.Dropdown(label="Marital", choices=["single", "married", "divorced"], value="married"),
        gr.Dropdown(label="Education", choices=["primary", "secondary", "tertiary", "unknown"], value="secondary"),
        gr.Radio(label="Default", choices=["no", "yes"], value="no"),
        gr.Number(label="Balance", value=1270),
        gr.Radio(label="Housing", choices=["no", "yes"], value="yes"),
        gr.Radio(label="Loan", choices=["no", "yes"], value="no"),
    ]


def create_campaign_inputs() -> tuple[list[gr.components.Component], gr.Button]:
    """Create campaign fields and predict button."""
    components = [
        gr.Dropdown(label="Contact", choices=["cellular", "telephone", "unknown"], value="cellular"),
        gr.Number(label="Day", value=5, precision=0),
        gr.Dropdown(label="Month", choices=list(MONTH_CHOICES), value="may"),
        gr.Number(label="Campaign", value=1, precision=0),
        gr.Number(label="Pdays", value=-1, precision=0),
        gr.Number(label="Previous", value=0, precision=0),
        gr.Dropdown(label="Poutcome", choices=["failure", "other", "success", "unknown"], value="unknown"),
    ]
    return components, gr.Button("Predict", variant="primary")


def create_input_components() -> UiInputs:
    """Create all Gradio input components."""
    with gr.Row():
        with gr.Column():
            profile_inputs = create_profile_inputs()
        with gr.Column():
            campaign_inputs, predict_button = create_campaign_inputs()
    return UiInputs(components=[*profile_inputs, *campaign_inputs], button=predict_button)


def create_output_components() -> UiOutputs:
    """Create Gradio output components."""
    with gr.Row():
        probability = gr.Number(label="Positive probability")
        predicted_label = gr.Textbox(label="Predicted label")
        predicted_class = gr.Number(label="Predicted class")
    explanation = gr.Textbox(label="Explanation", lines=3)
    return UiOutputs(components=[probability, predicted_label, predicted_class, explanation])


def create_model_status_components() -> tuple[gr.Textbox, gr.Button]:
    """Create model status and reload controls."""
    with gr.Row():
        model_status = gr.Textbox(label="Modelo em uso", value=model_status_text(), interactive=False)
        reload_button = gr.Button("Recarregar artefato")
    return model_status, reload_button


def bind_prediction_button(ui_inputs: UiInputs, ui_outputs: UiOutputs) -> None:
    """Bind the predict callback to Gradio components."""
    ui_inputs.button.click(
        fn=predict_from_ui,
        inputs=ui_inputs.components,
        outputs=ui_outputs.components,
    )


def bind_reload_button(model_status: gr.Textbox, reload_button: gr.Button) -> None:
    """Bind the model reload button."""
    reload_button.click(fn=reload_model_from_ui, inputs=None, outputs=model_status)


def create_gradio_app() -> gr.Blocks:
    """Create a compact manual testing UI."""
    with gr.Blocks(title="Bank Marketing Prediction") as demo:
        gr.Markdown("# Predicao de deposito bancario")
        gr.Markdown("Modelo operacional gerado pelo notebook atual, sem `duration`, usando threshold ajustado por F1.")
        model_status, reload_button = create_model_status_components()
        ui_inputs = create_input_components()
        ui_outputs = create_output_components()
        bind_reload_button(model_status, reload_button)
        bind_prediction_button(ui_inputs, ui_outputs)
    return demo
