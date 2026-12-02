"""Define transcript chunks, dense search, and Milvus-generated BM25 sparse vectors."""

from pymilvus import CollectionSchema, DataType, Function, FunctionType, MilvusClient
from pymilvus.milvus_client.index import IndexParams


def build_collection_schema(dimension: int | None) -> CollectionSchema | None:
    """Build the supplied explicit schema after the embedding output dimension is configured."""
    if dimension is None:
        return None
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise ValueError("Embedding dimension must be a positive integer.")
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
    for field in ("tenantid", "sessionid", "meeting_id"):
        schema.add_field(field, DataType.VARCHAR, max_length=36)
    schema.add_field("chunk_index", DataType.INT32)
    schema.add_field("chunk_text", DataType.VARCHAR, max_length=16384, enable_analyzer=True)
    schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=dimension)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("meta_data", DataType.JSON)
    schema.add_function(
        Function(
            name="transcript_bm25",
            function_type=FunctionType.BM25,
            input_field_names=["chunk_text"],
            output_field_names=["sparse_vector"],
        )
    )
    return schema


def build_collection_indexes() -> IndexParams:
    """Configure AUTOINDEX/COSINE dense search and SPARSE_INVERTED_INDEX/BM25 text search."""
    indexes = MilvusClient.prepare_index_params()
    indexes.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
    indexes.add_index(
        field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25"
    )
    return indexes
