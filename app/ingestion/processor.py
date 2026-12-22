import os
import sys
import uuid
import json
import logfire

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embeddings import (
    embed_texts,
    get_embedding_dim,
)

from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitters import chunk_text


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logfire.configure(service_name="enterprise-ingestion-service")


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROCESSED_DATA_DIR = "processed_data"

qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


# --------------------------------------------------
# LOCAL METADATA STORAGE
# --------------------------------------------------


def save_processed_locally(
    data: dict,
    source_type: str,
    filename: str,
) -> str:

    folder = os.path.join(
        PROCESSED_DATA_DIR,
        source_type,
    )

    os.makedirs(folder, exist_ok=True)

    safe_filename = os.path.basename(filename)

    dest = os.path.join(
        folder,
        f"{safe_filename}.json",
    )

    with open(dest, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

    return dest


# --------------------------------------------------
# QDRANT COLLECTION VALIDATION
# --------------------------------------------------


def ensure_collection():

    expected_dim = get_embedding_dim()
    collection_name = settings.QDRANT_COLLECTION

    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=expected_dim,
                distance=models.Distance.COSINE,
            ),
        )

        logfire.info(
            f"Created Qdrant collection '{collection_name}' "
            f"with {expected_dim}-dimensional vectors."
        )

        return

    collection_info = qdrant_client.get_collection(collection_name)

    actual_vectors = collection_info.config.params.vectors

    if not isinstance(actual_vectors, models.VectorParams):
        raise RuntimeError(
            "Named or multivector Qdrant configuration detected. "
            "Expected a single unnamed dense vector configuration."
        )

    actual_dim = actual_vectors.size

    if actual_dim != expected_dim:
        raise RuntimeError(
            f"Qdrant dimension mismatch! Collection '{collection_name}' "
            f"has {actual_dim} dimensions, but Jina is configured for "
            f"{expected_dim}. Use a separate collection or migrate safely."
        )

    logfire.info(
        f"Qdrant collection '{collection_name}' verified: {actual_dim} dimensions."
    )


# --------------------------------------------------
# FILE PROCESSING
# --------------------------------------------------


def process_file(
    file_path: str,
    filename: str,
    source_type: str,
):

    with logfire.span(
        "Processing File",
        file=filename,
        source=source_type,
    ):
        try:
            # 1. Extract text
            ext = filename.lower().rsplit(".", 1)[-1]

            if ext == "pdf":
                full_text = parse_pdf(file_path)

            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)

            elif ext == "txt":
                full_text = parse_text(file_path)

            elif ext in ("docx", "pptx"):
                from app.ingestion.loaders.office import parse_office

                full_text = parse_office(file_path)

            else:
                logfire.warning(f"Unsupported file type: {filename}")

                return

            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename}.")

                return

            # 2. Chunk text
            chunks = chunk_text(full_text)

            if not chunks:
                logfire.warning(f"No chunks generated for {filename}.")
                return

            # 3. Save processed metadata
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
                "embedding_model": settings.JINA_EMBEDDING_MODEL,
                "embedding_dimension": get_embedding_dim(),
            }

            local_path = save_processed_locally(
                processed_data,
                source_type,
                filename,
            )

            logfire.info(f"Saved processed data: {local_path}")

            # 4. Generate Jina passage embeddings
            with logfire.span("Jina Vectorizing and Indexing"):
                embeddings = embed_texts(chunks)

                if len(embeddings) != len(chunks):
                    raise RuntimeError("Embedding count does not match chunk count.")

                # 5. Deterministic point IDs
                points = []

                for index, (chunk, vector) in enumerate(zip(chunks, embeddings)):
                    point_identity = f"{source_type}:{filename}:{index}"

                    point_id = str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            point_identity,
                        )
                    )

                    points.append(
                        models.PointStruct(
                            id=point_id,
                            vector=vector,
                            payload={
                                "text": chunk,
                                "source": filename,
                                "source_type": source_type,
                                "chunk_index": index,
                                "embedding_model": (settings.JINA_EMBEDDING_MODEL),
                            },
                        )
                    )

                # 6. Upsert into Jina collection
                qdrant_client.upsert(
                    collection_name=settings.QDRANT_COLLECTION,
                    points=points,
                    wait=True,
                )

                logfire.info(f"Indexed {len(points)} Jina vectors from {filename}.")

        except Exception:
            logfire.exception(f"Failed to process {filename}")

            raise


# --------------------------------------------------
# DIRECTORY PROCESSING
# --------------------------------------------------


def process_directory(
    dir_path: str,
    source_type: str,
):

    with logfire.span(
        "Scanning Directory",
        path=dir_path,
        source=source_type,
    ):
        files = [
            filename
            for filename in os.listdir(dir_path)
            if os.path.isfile(os.path.join(dir_path, filename))
        ]

        logfire.info(f"Found {len(files)} files in {dir_path}.")

        for filename in files:
            print(
                f"\nDEBUG: Starting file: {filename}",
                flush=True,
            )

            process_file(
                os.path.join(dir_path, filename),
                filename,
                source_type,
            )

            print(
                f"DEBUG: Finished file: {filename}",
                flush=True,
            )


# --------------------------------------------------
# UNIVERSAL INGESTION
# --------------------------------------------------


def run_universal_ingestion(
    base_dir: str,
    explicit_source_type: str = None,
    wipe: bool = False,
):

    with logfire.span(
        "Universal Ingestion Started",
        base_directory=base_dir,
    ):
        # Explicitly requested wipe only
        if wipe:
            if qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                qdrant_client.delete_collection(settings.QDRANT_COLLECTION)

                logfire.warning(f"Collection '{settings.QDRANT_COLLECTION}' deleted.")

        # Create or validate collection
        ensure_collection()

        # Find subdirectories
        subdirs = [
            directory
            for directory in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, directory))
        ]

        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type

            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()

                source_type = (
                    "true"
                    if "true" in base_name
                    else "noisy"
                    if "noisy" in base_name
                    else "general"
                )

            logfire.info(f"Processing directory as '{source_type}'.")

            process_directory(
                base_dir,
                source_type,
            )

        else:
            for subdir in subdirs:
                source_type = (
                    "true"
                    if "true" in subdir.lower()
                    else "noisy"
                    if "noisy" in subdir.lower()
                    else subdir
                )

                process_directory(
                    os.path.join(base_dir, subdir),
                    source_type,
                )


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    wipe_requested = "--wipe" in sys.argv

    clean_args = [argument for argument in sys.argv if argument != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"

    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")

        sys.exit(1)

    run_universal_ingestion(
        target_dir,
        explicit_source_type=explicit_type,
        wipe=wipe_requested,
    )

    logfire.info("Ingestion job completed.")
