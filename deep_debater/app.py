"""Textual TUI application for DeepDebater 2.0 (format-aware)."""

from __future__ import annotations

import os
from typing import ClassVar

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.reactive import reactive
from textual.widgets import Footer, Header, Label, RichLog, Static

from deep_debater.config import DebateConfig
from deep_debater.debate import DEBATE_STEPS, Debate


class StepIndicator(Static):
    """Shows a single debate step with status icon."""

    STEP_ICONS = {"pending": "○ ", "active": "▶ ", "done": "✓ ", "error": "✗ "}

    status = reactive("pending")
    step_name = reactive("")

    def __init__(self, step_name: str, display_label: str = "", **kwargs):
        super().__init__(**kwargs)
        self.step_name = step_name
        self.display_label = display_label or step_name

    def render(self) -> str:
        icon = self.STEP_ICONS.get(self.status, "  ")
        return f"{icon}{self.display_label}"

    def watch_status(self, new_status: str):
        self.remove_class("pending", "active", "done", "error")
        self.add_class(new_status)


class DebateFlow(VerticalScroll):
    """Left panel: shows all debate steps for the active format."""

    DEFAULT_CSS = """
    DebateFlow {
        width: 34;
        border: solid $primary;
        padding: 1;
    }
    DebateFlow StepIndicator {
        height: 1;
        color: $text-muted;
    }
    DebateFlow StepIndicator.active {
        color: $warning;
        text-style: bold;
    }
    DebateFlow StepIndicator.done {
        color: $success;
    }
    DebateFlow StepIndicator.error {
        color: $error;
    }
    """

    def __init__(self, config: DebateConfig | None = None, **kwargs):
        super().__init__(**kwargs)
        self._config = config
        self.indicators: dict[str, StepIndicator] = {}

    def compose(self) -> ComposeResult:
        fmt = self._config.debate_format if self._config else None
        steps = list(fmt.steps) if fmt else DEBATE_STEPS
        yield Label("[bold]Debate Flow[/bold]")
        if fmt:
            yield Label(f"[dim]{fmt.id}[/dim]")
        yield Label("")
        for step in steps:
            lbl = fmt.label(step, step) if fmt else step
            indicator = StepIndicator(step, display_label=lbl)
            self.indicators[step] = indicator
            yield indicator

    def set_active(self, step: str):
        for name, ind in self.indicators.items():
            if name == step:
                ind.status = "active"
            elif ind.status == "active":
                ind.status = "pending"

    def set_done(self, step: str):
        if step in self.indicators:
            self.indicators[step].status = "done"

    def set_error(self, step: str):
        if step in self.indicators:
            self.indicators[step].status = "error"


class StatusBar(Static):
    """Shows current activity and sub-step progress."""

    DEFAULT_CSS = """
    StatusBar {
        height: 3;
        border: solid $accent;
        padding: 0 1;
    }
    """

    message = reactive("Ready to debate!")

    def render(self) -> str:
        return f"[bold]{self.message}[/bold]"


class OutputPanel(RichLog):
    """Right panel: shows live output of the debate."""

    DEFAULT_CSS = """
    OutputPanel {
        border: solid $secondary;
    }
    """


class TopicInput(Static):
    """Initial screen for entering the debate topic."""

    DEFAULT_CSS = """
    TopicInput {
        align: center middle;
        width: 80;
        height: 12;
        border: double $primary;
        padding: 2;
    }
    """

    def compose(self) -> ComposeResult:
        from textual.widgets import Button, Input

        yield Label("[bold]DeepDebater 2.0[/bold] - AI Policy & Parliamentary Debate Simulator\n")
        yield Label("Enter the debate resolution:")
        yield Input(
            placeholder="Resolved: Japan should adopt binding safety regulations for frontier AI...",
            id="topic-input",
        )
        yield Label("")
        yield Button("Start Debate", variant="primary", id="start-btn")


class DeepDebaterApp(App):
    """The DeepDebater 2.0 TUI application."""

    TITLE = "DeepDebater 2.0"
    SUB_TITLE = "Local + Frontier AI Debate Simulator"

    CSS = """
    Screen {
        layout: grid;
        grid-size: 1;
    }
    #debate-screen {
        layout: horizontal;
        display: none;
    }
    #topic-screen {
        align: center middle;
        height: 100%;
    }
    .visible {
        display: block !important;
    }
    #right-panel {
        width: 1fr;
    }
    """

    BINDINGS: ClassVar = [
        Binding("q", "quit", "Quit"),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(self, config: DebateConfig | None = None, topic: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self._config = config
        self._topic = topic
        self._debate: Debate | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        if self._topic:
            yield self._make_debate_screen()
        else:
            yield Vertical(TopicInput(), id="topic-screen")
            yield self._make_debate_screen()
        yield Footer()

    def _make_debate_screen(self) -> Horizontal:
        return Horizontal(
            DebateFlow(config=self._config),
            Vertical(
                StatusBar(),
                OutputPanel(highlight=True, markup=True),
                id="right-panel",
            ),
            id="debate-screen",
        )

    def on_mount(self):
        if self._topic:
            screen = self.query_one("#debate-screen")
            screen.add_class("visible")
            self._start_debate(self._topic)

    def on_button_pressed(self, event) -> None:
        if event.button.id != "start-btn":
            return
        from textual.widgets import Input

        topic_input = self.query_one("#topic-input", Input)
        topic = topic_input.value.strip()
        if not topic:
            return
        self.query_one("#topic-screen").styles.display = "none"
        screen = self.query_one("#debate-screen")
        screen.add_class("visible")
        self._start_debate(topic)

    def _start_debate(self, topic: str):
        if not self._config:
            api_key = os.environ.get("OPENAI_API_KEY", "")
            self._config = DebateConfig(
                openai_api_key=api_key,
                provider="openai" if api_key else "local-mlx",
            )

        self._debate = Debate(topic=topic, config=self._config)
        self._debate.on_event = self._handle_debate_event

        output = self.query_one(OutputPanel)
        fmt = self._config.debate_format
        output.write(f"[bold green]Topic:[/bold green] {topic}")
        output.write(
            f"[dim]Format: {fmt.name} | Provider: {self._config.provider} "
            f"| Model: {self._config.llm_model} | Evidence: {self._config.evidence_mode}[/dim]\n"
        )
        self._run_debate()

    @work(thread=True)
    def _run_debate(self):
        try:
            self._debate.run()
            self.call_from_thread(self._on_debate_complete)
        except Exception as e:
            self.call_from_thread(self._on_debate_error, str(e))

    def _handle_debate_event(self, event: dict):
        evt_type = event.get("type", "")
        if evt_type == "step_start":
            self.call_from_thread(self._update_step_start, event.get("step", ""))
        elif evt_type == "step_complete":
            self.call_from_thread(self._update_step_complete, event.get("step", ""))
        elif evt_type == "step":
            self.call_from_thread(self._update_status, event.get("message", ""))
        elif evt_type == "card_cut":
            self.call_from_thread(
                self._log,
                f"[cyan]Cut {event.get('year')} card:[/cyan] {event.get('cite')} — {event.get('tag', '')[:70]}",
            )
        elif evt_type == "evidence_found":
            self.call_from_thread(
                self._log, f"[green]Evidence approved (iteration {event.get('iteration', 0)})[/green]"
            )
        elif evt_type == "warning":
            self.call_from_thread(self._log, f"[yellow]Warning: {event.get('message', '')}[/yellow]")

    def _update_step_start(self, step: str):
        self.query_one(DebateFlow).set_active(step)
        self.query_one(StatusBar).message = f"Working on: {step}"
        output = self.query_one(OutputPanel)
        output.write(f"\n[bold yellow]{'=' * 50}[/bold yellow]")
        output.write(f"[bold yellow]  {step}[/bold yellow]")
        output.write(f"[bold yellow]{'=' * 50}[/bold yellow]\n")

    def _update_step_complete(self, step: str):
        self.query_one(DebateFlow).set_done(step)
        self.query_one(OutputPanel).write(f"[green]  {step} complete![/green]\n")

    def _update_status(self, msg: str):
        self.query_one(StatusBar).message = msg
        self.query_one(OutputPanel).write(f"  [dim]{msg}[/dim]")

    def _log(self, msg: str):
        self.query_one(OutputPanel).write(f"  {msg}")

    def _on_debate_complete(self):
        self.query_one(StatusBar).message = "Debate complete!"
        output = self.query_one(OutputPanel)
        output.write("\n[bold green]" + "=" * 50 + "[/bold green]")
        output.write("[bold green]  DEBATE COMPLETE![/bold green]")
        output.write("[bold green]" + "=" * 50 + "[/bold green]")
        output.write(f"\n[dim]Outputs saved in {self._config.output_dir}/[/dim]")

    def _on_debate_error(self, error: str):
        self.query_one(StatusBar).message = "Error!"
        self.query_one(OutputPanel).write(f"\n[red bold]Error: {error}[/red bold]")


def run_app(config: DebateConfig | None = None, topic: str | None = None):
    """Launch the DeepDebater 2.0 TUI."""
    app = DeepDebaterApp(config=config, topic=topic)
    app.run()
