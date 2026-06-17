import json
import sys
from datetime import datetime

try:
    import requests
    import numpy as np
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install requests numpy")
    sys.exit(1)

BASE_URL = "http://127.0.0.1:8000"

def make_rect_points(x1, y1, x2, y2):
    return [
        {"x": x1, "y": y1},
        {"x": x2, "y": y1},
        {"x": x2, "y": y2},
        {"x": x1, "y": y2}
    ]

def make_polygon_points(cx, cy, r, n=8):
    points = []
    for i in range(n):
        angle = 2 * 3.14159265 * i / n
        points.append({
            "x": int(cx + r * np.cos(angle)),
            "y": int(cy + r * np.sin(angle))
        })
    return points

def test_1_collaboration_stats():
    print("\n" + "=" * 60)
    print("TEST 1: Collaboration Stats")
    print("=" * 60)
    r = requests.get(f"{BASE_URL}/api/collaboration/stats")
    assert r.status_code == 200, f"Status {r.status_code}"
    data = r.json()
    print(f"  total_versions_stored: {data['total_versions_stored']}")
    print(f"  num_images_with_versions: {data['num_images_with_versions']}")
    print(f"  available_colormaps: {data['available_colormaps']}")
    print("  PASSED")

def test_2_submit_versions():
    print("\n" + "=" * 60)
    print("TEST 2: Submit Annotation Versions (3 doctors)")
    print("=" * 60)

    image_id = "ct_scan_001"
    submitted = []

    submissions = [
        {
            "user_id": "dr_zhang",
            "user_name": "Dr. Zhang",
            "role": "senior",
            "annotations": [
                {
                    "id": "z_tumor_1",
                    "label": "Tumor",
                    "points": make_rect_points(300, 250, 450, 400),
                    "color": "#FF0000",
                    "arrow": True
                },
                {
                    "id": "z_nodule_1",
                    "label": "Nodule",
                    "points": make_polygon_points(600, 350, 50),
                    "color": "#FFAA00",
                    "arrow": False
                }
            ]
        },
        {
            "user_id": "dr_li",
            "user_name": "Dr. Li",
            "role": "attending",
            "annotations": [
                {
                    "id": "l_tumor_1",
                    "label": "Tumor",
                    "points": make_rect_points(320, 260, 460, 410),
                    "color": "#FF0000",
                    "arrow": True
                },
                {
                    "id": "l_nodule_1",
                    "label": "Nodule",
                    "points": make_polygon_points(610, 340, 48),
                    "color": "#FFAA00",
                    "arrow": False
                }
            ]
        },
        {
            "user_id": "dr_wang",
            "user_name": "Dr. Wang",
            "role": "annotator",
            "annotations": [
                {
                    "id": "w_tumor_1",
                    "label": "Tumor",
                    "points": make_rect_points(280, 240, 440, 390),
                    "color": "#FF0000",
                    "arrow": True
                },
                {
                    "id": "w_extra",
                    "label": "Calcification",
                    "points": make_polygon_points(150, 200, 30),
                    "color": "#888888",
                    "arrow": False
                }
            ]
        }
    ]

    for i, sub in enumerate(submissions):
        payload = {
            "image_id": image_id,
            "frame_index": 0,
            **sub
        }
        r = requests.post(f"{BASE_URL}/api/collaboration/versions", json=payload)
        assert r.status_code == 200, f"Submit {i+1} failed: {r.status_code} - {r.text}"
        data = r.json()
        print(f"  [{i+1}] {sub['user_name']} ({sub['role']}): "
              f"version_id={data['version_id']}, v{data['version_number']}, "
              f"annotations={data['metadata']['num_annotations']}")
        submitted.append(data)

    assert len(submitted) == 3
    assert submitted[0]["version_number"] == 1
    assert submitted[1]["version_number"] == 2
    assert submitted[2]["version_number"] == 3
    print("  PASSED")
    return submitted

def test_3_version_history(versions):
    print("\n" + "=" * 60)
    print("TEST 3: Version History")
    print("=" * 60)

    r = requests.get(f"{BASE_URL}/api/collaboration/history/ct_scan_001?frame_index=0")
    assert r.status_code == 200
    data = r.json()
    print(f"  total_versions: {data['total_versions']}")
    for v in data["versions"]:
        print(f"    v{v['version_number']} {v['version_id']}: "
              f"{v['user']['user_name']} ({v['user']['role']}) - "
              f"{v['metadata']['num_annotations']} annotations")
    assert data["total_versions"] >= 3
    print("  PASSED")

def test_4_get_single_version(versions):
    print("\n" + "=" * 60)
    print("TEST 4: Get Single Version")
    print("=" * 60)

    vid = versions[0]["version_id"]
    r = requests.get(f"{BASE_URL}/api/collaboration/versions/{vid}")
    assert r.status_code == 200
    data = r.json()
    assert data["version_id"] == vid
    assert data["user"]["user_id"] == "dr_zhang"
    print(f"  Retrieved {vid}: {data['user']['user_name']}, {len(data['annotations'])} annotations")
    print("  PASSED")

def test_5_annotators_list():
    print("\n" + "=" * 60)
    print("TEST 5: Annotators List")
    print("=" * 60)

    r = requests.get(f"{BASE_URL}/api/collaboration/annotators/ct_scan_001?frame_index=0")
    assert r.status_code == 200
    data = r.json()
    print(f"  num_annotators: {data['num_annotators']}")
    for a in data["annotators"]:
        print(f"    {a['user_name']} ({a['role']}): {a['version_count']} versions")
    assert data["num_annotators"] == 3
    print("  PASSED")

def test_6_pairwise_consistency(versions):
    print("\n" + "=" * 60)
    print("TEST 6: Pairwise Consistency (IoU)")
    print("=" * 60)

    va = versions[0]["version_id"]
    vb = versions[1]["version_id"]

    r = requests.get(
        f"{BASE_URL}/api/collaboration/consistency/pairwise"
        f"?version_a={va}&version_b={vb}"
    )
    assert r.status_code == 200, f"Status {r.status_code}: {r.text}"
    data = r.json()
    print(f"  version_a={va[:12]}..., version_b={vb[:12]}...")
    print(f"  mean_iou: {data['mean_iou']}")
    print(f"  matched_pairs: {data['matched_pairs']}")
    print(f"  unmatched_in_a: {data['unmatched_in_a']}")
    print(f"  unmatched_in_b: {data['unmatched_in_b']}")
    print(f"  overall_consistency: {data['overall_consistency']}")
    for pair in data["per_annotation_iou"]:
        print(f"    {pair['label_a']} IoU={pair['iou']:.4f} "
              f"(area_a={pair['area_a']:.0f}, area_b={pair['area_b']:.0f})")

    assert data["matched_pairs"] >= 1
    assert data["mean_iou"] > 0.5
    print("  PASSED")

def test_7_multi_user_consistency():
    print("\n" + "=" * 60)
    print("TEST 7: Multi-User Consistency")
    print("=" * 60)

    r = requests.get(
        f"{BASE_URL}/api/collaboration/consistency/multi-user"
        f"?image_id=ct_scan_001&frame_index=0"
    )
    assert r.status_code == 200, f"Status {r.status_code}: {r.text}"
    data = r.json()
    print(f"  num_annotators: {data['num_annotators']}")
    print(f"  pairwise_mean_iou: {data['pairwise_mean_iou']}")
    print(f"  consensus_score: {data['consensus_score']}")
    for uid, stats in data["per_user_stats"].items():
        print(f"    {stats['user_name']}: mean_iou_with_others={stats['mean_iou_with_others']:.4f}")
    print(f"  pairwise_matrix:")
    for i, row in enumerate(data["pairwise_matrix"]):
        print(f"    {data['user_order'][i]}: {[f'{v:.3f}' for v in row]}")

    assert data["num_annotators"] == 3
    assert data["consensus_score"] > 0.3
    print("  PASSED")

def test_8_diff_heatmap(versions):
    print("\n" + "=" * 60)
    print("TEST 8: Diff Heatmap Generation")
    print("=" * 60)

    va = versions[0]["version_id"]
    vb = versions[2]["version_id"]

    r = requests.get(
        f"{BASE_URL}/api/collaboration/heatmap/diff"
        f"?version_a={va}&version_b={vb}&colormap=jet"
    )
    assert r.status_code == 200, f"Status {r.status_code}: {r.text}"
    assert r.headers["content-type"] == "image/png"
    size = len(r.content)
    diff_ratio = r.headers.get("X-Diff-Ratio", "unknown")
    inter = r.headers.get("X-Intersection-Pixels", "unknown")
    only_a = r.headers.get("X-Only-A-Pixels", "unknown")
    only_b = r.headers.get("X-Only-B-Pixels", "unknown")
    print(f"  PNG size: {size} bytes")
    print(f"  diff_ratio: {diff_ratio}")
    print(f"  intersection_pixels: {inter}")
    print(f"  only_a_pixels: {only_a}")
    print(f"  only_b_pixels: {only_b}")
    assert size > 1000
    print("  PASSED (PNG image generated)")

def test_9_add_training_samples():
    print("\n" + "=" * 60)
    print("TEST 9: Add Arbitration Training Samples")
    print("=" * 60)

    samples = [
        ("dr_zhang", "senior", 0.92, 15000, "Tumor", 3),
        ("dr_li", "attending", 0.85, 12000, "Tumor", 5),
        ("dr_wang", "annotator", 0.70, 10000, "Nodule", 2),
        ("dr_chen", "senior", 0.95, 18000, "Tumor", 7),
        ("dr_zhao", "attending", 0.78, 9000, "Calcification", 4)
    ]

    for user_id, role, cons, area, label, vn in samples:
        r = requests.post(
            f"{BASE_URL}/api/collaboration/arbitrate/train-sample"
            f"?user_id={user_id}&user_role={role}"
            f"&historical_consistency={cons}&annotation_area={area}"
            f"&label={label}&version_number={vn}"
        )
        assert r.status_code == 200

    r = requests.get(f"{BASE_URL}/api/collaboration/stats")
    data = r.json()
    print(f"  training_samples: {data['arbitration_training_samples']}")
    print(f"  model_trained: {data['arbitration_model_trained']}")
    assert data["arbitration_training_samples"] >= 5
    print("  PASSED")

def test_10_arbitration(versions):
    print("\n" + "=" * 60)
    print("TEST 10: Annotation Arbitration")
    print("=" * 60)

    vids = [v["version_id"] for v in versions]

    payload = {
        "image_id": "ct_scan_001",
        "frame_index": 0,
        "version_ids": vids,
        "method": "logistic_regression",
        "iou_threshold": 0.5
    }

    r = requests.post(f"{BASE_URL}/api/collaboration/arbitrate", json=payload)
    assert r.status_code == 200, f"Status {r.status_code}: {r.text}"
    data = r.json()
    print(f"  input_versions: {len(data['input_versions'])}")
    print(f"  method: {data['method']}")
    print(f"  consensus_level: {data['consensus_level']}")
    print(f"  recommended_annotations: {len(data['recommended_annotations'])}")
    for ann in data["recommended_annotations"]:
        conf = data["confidence_scores"].get(ann["id"], "N/A")
        print(f"    {ann['label']}: confidence={conf}, points={len(ann['points'])}")

    print(f"  model_info:")
    mi = data["model_info"]
    print(f"    model_trained: {mi['model_trained']}")
    print(f"    num_training_samples: {mi['num_training_samples']}")
    print(f"    user_reliability_scores: {mi['user_reliability_scores']}")
    if mi.get("lr_weights"):
        print(f"    lr_weights: {[f'{w:.4f}' for w in mi['lr_weights']]}")
        print(f"    lr_bias: {mi['lr_bias']}")

    assert len(data["recommended_annotations"]) >= 1
    print("  PASSED")

def main():
    print("\n" + "#" * 60)
    print("#  COLLABORATIVE ANNOTATION REVIEW WORKFLOW TESTS")
    print("#" * 60)

    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        if r.status_code != 200:
            raise ConnectionError(f"Health check failed: {r.status_code}")
        print(f"\nServer OK at {BASE_URL}")
    except Exception as e:
        print(f"\nERROR: Cannot connect to server at {BASE_URL}: {e}")
        print("Make sure the server is running: python -m uvicorn app.main:app --reload")
        sys.exit(1)

    test_1_collaboration_stats()
    versions = test_2_submit_versions()
    test_3_version_history(versions)
    test_4_get_single_version(versions)
    test_5_annotators_list()
    test_6_pairwise_consistency(versions)
    test_7_multi_user_consistency()
    test_8_diff_heatmap(versions)
    test_9_add_training_samples()
    test_10_arbitration(versions)

    print("\n" + "#" * 60)
    print("#  ALL TESTS PASSED")
    print("#" * 60 + "\n")

if __name__ == "__main__":
    main()
