"""
cli.py - Entry point for Legal RAG CLI
"""
import sys
import os
from dotenv import load_dotenv
load_dotenv()

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from rich.markdown import Markdown
from rich import box

console = Console()

BANNER = """
[bold deep_sky_blue3]
 ██╗     ███████╗██╗  ██╗ █████╗ ██╗
 ██║     ██╔════╝╚██╗██╔╝██╔══██╗██║
 ██║     █████╗   ╚███╔╝ ███████║██║
 ██║     ██╔══╝   ██╔██╗ ██╔══██║██║
 ███████╗███████╗██╔╝ ██╗██║  ██║██║
 ╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝
[/bold deep_sky_blue3][dim]  Legal Document Intelligence — RAG System[/dim]
"""

@click.group()
def cli():
    """LexAI – Chat with your legal documents using RAG."""
    pass

@cli.command()
@click.argument("pdf_paths", nargs=-1, required=True,
                type=click.Path(exists=True, dir_okay=False))
def ingest(pdf_paths):
    """Ingest one or more PDF files into the vector database."""
    from core.document_processor import ingest_pdf
    from pathlib import Path

    console.print(BANNER)
    console.rule("[bold]Document Ingestion[/bold]")

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan")
    table.add_column("File", style="white")
    table.add_column("Chunks", justify="right", style="green")
    table.add_column("Status", justify="center")

    for pdf in pdf_paths:
        try:
            result = ingest_pdf(pdf)
            if result["skipped"]:
                table.add_row(result["filename"], "—",
                              "[yellow]Already indexed[/yellow]")
            else:
                table.add_row(result["filename"],
                              str(result["chunks"]),
                              "[bold green]✓ Indexed[/bold green]")
        except Exception as exc:
            table.add_row(Path(pdf).name, "—",
                          f"[bold red]✗ Error: {exc}[/bold red]")

    console.print(table)

@cli.command("list")
def list_docs():
    """List all indexed documents."""
    from core.document_processor import list_documents

    docs = list_documents()
    if not docs:
        console.print("[yellow]No documents indexed yet.[/yellow]")
        return

    table = Table(title="Indexed Documents", box=box.ROUNDED,
                  header_style="bold cyan")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Filename", style="white")

    for i, doc in enumerate(docs, 1):
        table.add_row(str(i), doc)

    console.print(table)

@cli.command()
@click.argument("filename")
def delete(filename):
    """Remove a document from the vector database."""
    from core.document_processor import delete_document

    n = delete_document(filename)
    if n:
        console.print(f"[green]Deleted {n} chunks for '{filename}'.[/green]")
    else:
        console.print(f"[yellow]No chunks found for '{filename}'.[/yellow]")

@cli.command()
@click.argument("question")
@click.option("--show-sources", is_flag=True, default=False)
def ask(question, show_sources):
    """Ask a single question."""
    from core.qa_engine import answer
    from core.document_processor import list_documents

    if not list_documents():
        console.print("[red]No documents indexed. Run: python cli.py ingest <file.pdf>[/red]")
        sys.exit(1)

    with console.status("[bold cyan]Thinking…[/bold cyan]"):
        result = answer(question)

    console.print(Panel(Markdown(result["answer"]),
                        title="[bold deep_sky_blue3]LexAI Answer[/bold deep_sky_blue3]",
                        border_style="deep_sky_blue3"))

    if show_sources:
        table = Table(title="Sources", box=box.SIMPLE, header_style="bold magenta")
        table.add_column("Document", style="white")
        table.add_column("Chunk", justify="right", style="cyan")
        table.add_column("Similarity", justify="right", style="green")
        for s in result["sources"]:
            table.add_row(s["source"], str(s["chunk_index"]), str(s["score"]))
        console.print(table)

@cli.command()
def chat():
    """Start interactive Q&A session."""
    from core.qa_engine import answer_stream
    from core.document_processor import list_documents

    console.print(BANNER)
    docs = list_documents()
    if not docs:
        console.print("[red]No documents indexed. Run: python cli.py ingest <file.pdf>[/red]")
        sys.exit(1)

    doc_list = "  •  ".join(docs)
    console.print(Panel(f"[dim]{doc_list}[/dim]",
                        title="[bold]Loaded Documents[/bold]",
                        border_style="dim"))
    console.print("[dim]Type /quit to exit · /clear to reset · /docs to list[/dim]\n")

    history = []
    while True:
        try:
            question = Prompt.ask("[bold deep_sky_blue3]You[/bold deep_sky_blue3]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not question.strip():
            continue
        if question.lower() in ("/quit", "/exit"):
            console.print("[dim]Goodbye![/dim]")
            break
        if question.lower() == "/clear":
            history.clear()
            console.print("[yellow]History cleared.[/yellow]")
            continue
        if question.lower() == "/docs":
            for d in list_documents():
                console.print(f"  [green]•[/green] {d}")
            continue

        console.print()
        console.print("[bold green]LexAI[/bold green] ", end="")

        full_response = []
        try:
            for delta in answer_stream(question, history=history):
                console.print(delta, end="")
                full_response.append(delta)
        except Exception as exc:
            console.print(f"\n[red]Error: {exc}[/red]")
            continue

        console.print("\n")
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": "".join(full_response)})
        if len(history) > 20:
            history = history[-20:]

if __name__ == "__main__":
    cli()