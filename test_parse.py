import json
from urllib.parse import urlparse
import re

def extract_scene_key(url, article_url):
    """
    Extracts a unique grouping key combining article_url and the scene name.
    
    Example URL: https://www.dxomark.com/wp-content/uploads/medias/post-106688/ArtOnTablet_SamsungGalaxyS22Ultra_Exynos_DxOMark_05-00.jpg
    The scene is "ArtOnTablet".
    """
    path = urlparse(url).path
    filename = path.split("/")[-1]
    
    # Usually the format is SceneName_DeviceName_...
    # split by first underscore
    parts = filename.split("_")
    if len(parts) > 1:
        scene_name = parts[0]
        # Some scene names might have numbers or variations, but mostly they are clean
    else:
        # Fallback if no underscore
        scene_name = filename.split(".")[0]
        
    # Crucial: Include article_url to avoid merging scenes with same name from different articles
    return f"{article_url}::{scene_name}"

groups = {}
with open("/home/jk438520/uw/ZPML/experiment/dxomark/dataset_cleaned.jsonl", "r") as f:
    for line in f:
        data = json.loads(line)
        key = extract_scene_key(data["image_url"], data["article_url"])
        if key not in groups:
            groups[key] = []
        groups[key].append(data["image"])

# Print some group stats
print(f"Total entries processed: {sum(len(v) for v in groups.values())}")
print(f"Total unique groups: {len(groups)}")
valid_groups = {k: v for k, v in groups.items() if len(v) > 1}
print(f"Groups with >1 image: {len(valid_groups)}")
valid_images = sum(len(v) for v in valid_groups.values())
print(f"Total images in valid pairs/groups: {valid_images}")

print("\nSample groups:")
count = 0
for k, v in valid_groups.items():
    print(f"Group: {k}")
    print(f"  Images: {v}")
    count += 1
    if count >= 3:
        break
