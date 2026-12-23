"""List available PushT / TwoRooms / Reacher / JEPA-WM datasets on Hugging Face Hub."""

from __future__ import annotations

import ssl
import certifi
import httpx2
from huggingface_hub import HfApi
from huggingface_hub.utils import set_client_factory


def main() -> None:
    ctx = ssl.create_default_context(cafile=certifi.where())
    set_client_factory(lambda: httpx2.Client(verify=ctx, follow_redirects=True, timeout=30.0))
    api = HfApi()

    for label, kwargs in [
        ("facebook/jepa-wms files", None),
        ("author=quentinll", {"author": "quentinll"}),
        ("author=galilai-group", {"author": "galilai-group"}),
        ("search=pusht", {"search": "pusht", "limit": 10}),
    ]:
        try:
            if kwargs is None:
                files = api.list_repo_files("facebook/jepa-wms", repo_type="dataset")
                print("facebook/jepa-wms dataset:", files[:25])
            else:
                ds = list(api.list_datasets(**kwargs))
                print(label, "->", [d.id for d in ds[:10]])
        except Exception as e:
            print(label, "ERR:", e)


if __name__ == "__main__":
    main()
