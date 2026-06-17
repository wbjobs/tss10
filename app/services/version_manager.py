import uuid
import logging
from datetime import datetime, timezone
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from app.models.schemas import (
    AnnotationVersion,
    AnnotationVersionSubmit,
    UserInfo,
    AnnotationItem,
    VersionHistory
)


logger = logging.getLogger(__name__)


@dataclass
class VersionStoreEntry:
    version: AnnotationVersion
    annotations_mask: Optional[object] = None


class AnnotationVersionManager:
    def __init__(self):
        self._versions: Dict[str, VersionStoreEntry] = {}
        self._image_frame_versions: Dict[Tuple[str, int], List[str]] = {}
        self._user_versions: Dict[str, List[str]] = {}

    def _generate_version_id(self) -> str:
        return f"v_{uuid.uuid4().hex[:12]}"

    def _get_next_version_number(self, image_id: str, frame_index: int) -> int:
        key = (image_id, frame_index)
        existing = self._image_frame_versions.get(key, [])
        return len(existing) + 1

    def submit_version(self, submit: AnnotationVersionSubmit) -> AnnotationVersion:
        version_id = self._generate_version_id()
        version_number = self._get_next_version_number(submit.image_id, submit.frame_index)
        now = datetime.now(timezone.utc).isoformat()

        user = UserInfo(
            user_id=submit.user_id,
            user_name=submit.user_name,
            role=submit.role
        )

        version = AnnotationVersion(
            version_id=version_id,
            version_number=version_number,
            image_id=submit.image_id,
            frame_index=submit.frame_index,
            user=user,
            annotations=submit.annotations,
            parent_version=submit.parent_version,
            comment=submit.comment,
            created_at=now,
            metadata={
                "num_annotations": len(submit.annotations),
                "labels": list(set(a.label for a in submit.annotations))
            }
        )

        entry = VersionStoreEntry(version=version)
        self._versions[version_id] = entry

        key = (submit.image_id, submit.frame_index)
        if key not in self._image_frame_versions:
            self._image_frame_versions[key] = []
        self._image_frame_versions[key].append(version_id)

        if submit.user_id not in self._user_versions:
            self._user_versions[submit.user_id] = []
        self._user_versions[submit.user_id].append(version_id)

        logger.info(
            f"Submitted version {version_id} (v{version_number}) "
            f"for image={submit.image_id}, frame={submit.frame_index}, "
            f"user={submit.user_name} ({submit.user_id}), "
            f"annotations={len(submit.annotations)}"
        )

        return version

    def get_version(self, version_id: str) -> Optional[AnnotationVersion]:
        entry = self._versions.get(version_id)
        return entry.version if entry else None

    def get_version_history(self, image_id: str, frame_index: int) -> VersionHistory:
        key = (image_id, frame_index)
        version_ids = self._image_frame_versions.get(key, [])
        versions = []

        for vid in version_ids:
            entry = self._versions.get(vid)
            if entry:
                versions.append(entry.version)

        versions.sort(key=lambda v: v.version_number)

        return VersionHistory(
            image_id=image_id,
            frame_index=frame_index,
            total_versions=len(versions),
            versions=versions
        )

    def get_user_versions(self, user_id: str) -> List[AnnotationVersion]:
        version_ids = self._user_versions.get(user_id, [])
        versions = []
        for vid in version_ids:
            entry = self._versions.get(vid)
            if entry:
                versions.append(entry.version)
        return versions

    def get_latest_version(self, image_id: str, frame_index: int) -> Optional[AnnotationVersion]:
        key = (image_id, frame_index)
        version_ids = self._image_frame_versions.get(key, [])
        if not version_ids:
            return None
        latest_id = version_ids[-1]
        entry = self._versions.get(latest_id)
        return entry.version if entry else None

    def get_annotators(self, image_id: str, frame_index: int) -> List[dict]:
        key = (image_id, frame_index)
        version_ids = self._image_frame_versions.get(key, [])
        users = {}

        for vid in version_ids:
            entry = self._versions.get(vid)
            if entry:
                v = entry.version
                if v.user.user_id not in users:
                    users[v.user.user_id] = {
                        "user_id": v.user.user_id,
                        "user_name": v.user.user_name,
                        "role": v.user.role,
                        "version_count": 0,
                        "latest_version": None,
                        "latest_time": None
                    }
                users[v.user.user_id]["version_count"] += 1
                if (users[v.user.user_id]["latest_version"] is None or
                        v.version_number > users[v.user.user_id]["latest_version"]):
                    users[v.user.user_id]["latest_version"] = v.version_number
                    users[v.user.user_id]["latest_time"] = v.created_at
                    users[v.user.user_id]["latest_version_id"] = v.version_id

        return list(users.values())

    def delete_version(self, version_id: str) -> bool:
        entry = self._versions.get(version_id)
        if not entry:
            return False

        v = entry.version
        key = (v.image_id, v.frame_index)

        if key in self._image_frame_versions:
            if version_id in self._image_frame_versions[key]:
                self._image_frame_versions[key].remove(version_id)

        if v.user.user_id in self._user_versions:
            if version_id in self._user_versions[v.user.user_id]:
                self._user_versions[v.user.user_id].remove(version_id)

        del self._versions[version_id]
        logger.info(f"Deleted version {version_id}")
        return True

    def compare_versions(
        self,
        version_a_id: str,
        version_b_id: str
    ) -> Optional[Tuple[AnnotationVersion, AnnotationVersion]]:
        va = self.get_version(version_a_id)
        vb = self.get_version(version_b_id)

        if not va or not vb:
            return None

        if va.image_id != vb.image_id or va.frame_index != vb.frame_index:
            return None

        return (va, vb)


version_manager = AnnotationVersionManager()
