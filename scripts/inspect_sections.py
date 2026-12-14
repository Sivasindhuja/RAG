
import os
from dotenv import load_dotenv
import weaviate
from weaviate.auth import Auth

load_dotenv(".env")

client = weaviate.connect_to_weaviate_cloud(
    cluster_url=os.getenv("WEAVIATE_URL"),
    auth_credentials=Auth.api_key(os.getenv("WEAVIATE_API_KEY")),
)

try:
    collection = client.collections.get(
        os.getenv("WEAVIATE_COLLECTION")
    )

    target_sections = ["2.1", "2.5.2", "3.6.8", "3.7.2.1"]

    result = collection.query.fetch_objects(
        limit=200,
        return_properties=[
            "chunk_id",
            "article",
            "section",
            "section_id",
            "clause_id",
            "heading",
            "chunk_type",
            "continuation_index",
            "continuation_count",
        ],
    )

    objects = result.objects

    print("Total objects fetched:", len(objects))

    for section in target_sections:
        exact_matches = [
            obj for obj in objects
            if str(obj.properties.get("section_id") or "").strip() == section
        ]

        print(f"\n{'=' * 55}")
        print(f"EXACT SECTION: {section}")
        print("Exact matches:", len(exact_matches))

        for obj in exact_matches:
            p = obj.properties
            print("Chunk ID:", p.get("chunk_id"))
            print("Section:", p.get("section"))
            print("Section ID:", p.get("section_id"))
            print("Clause ID:", p.get("clause_id"))
            print("Chunk type:", p.get("chunk_type"))
            print("Continuation index:", p.get("continuation_index"))
            print("Continuation count:", p.get("continuation_count"))
            print("Heading:", p.get("heading"))
            print("-" * 35)

finally:
    client.close()
