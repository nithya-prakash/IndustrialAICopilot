"""Knowledge graph over the manuals (GraphRAG): extraction, a Neo4j store and graph search."""

# The graph covers the four sample manuals, not the public DOE and PNNL documents.
SAMPLE_MANUALS = frozenset(
    {
        "electric_motor_manual.pdf",
        "air_compressor_manual.pdf",
        "centrifugal_pump_manual.pdf",
        "gearbox_conveyor_manual.pdf",
    }
)


def passage_key(chunk) -> str:
    """The id a passage has in the graph and in the question sets: "file:Section > Subsection"."""
    heading = chunk.section or ""
    if chunk.subsection:
        heading = f"{heading} > {chunk.subsection}"
    return f"{chunk.filename}:{heading}"
