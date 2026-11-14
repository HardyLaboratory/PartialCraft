"""Path management for BindCraft output directories"""

import os


class DesignPaths:
    """Manages directory structure for design outputs"""

    def __init__(self, base_path: str):
        """
        Initialize design paths

        Args:
            base_path: Base directory for all design outputs
        """
        self.base_path = base_path
        self._paths: dict[str, str] = {}
        self._create_directories()

    def _create_directories(self) -> None:
        """Create all required directories for design pipeline"""
        directory_names = [
            "Accepted",
            "Accepted/Ranked",
            "Accepted/Animation",
            "Accepted/Plots",
            "Accepted/Pickle",
            "Trajectory",
            "Trajectory/Relaxed",
            "Trajectory/Plots",
            "Trajectory/Clashing",
            "Trajectory/LowConfidence",
            "Trajectory/Animation",
            "Trajectory/Pickle",
            "MPNN",
            "MPNN/Binder",
            "MPNN/Sequences",
            "MPNN/Relaxed",
            "Rejected"
        ]

        for name in directory_names:
            path = os.path.join(self.base_path, name)
            os.makedirs(path, exist_ok=True)
            self._paths[name] = path

    def __getitem__(self, key: str) -> str:
        """Get path by key"""
        return self._paths[key]

    def get(self, key: str, default: str | None = None) -> str:
        """Get path by key with optional default"""
        return self._paths.get(key, default)

    @property
    def accepted(self) -> str:
        """Path to accepted designs"""
        return self._paths["Accepted"]

    @property
    def trajectory(self) -> str:
        """Path to trajectories"""
        return self._paths["Trajectory"]

    @property
    def mpnn(self) -> str:
        """Path to MPNN designs"""
        return self._paths["MPNN"]

    @property
    def rejected(self) -> str:
        """Path to rejected designs"""
        return self._paths["Rejected"]
