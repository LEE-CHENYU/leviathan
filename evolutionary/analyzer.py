"""Analysis and trajectory-tracing tools for the Evolutionary Leviathan."""

from __future__ import annotations

from collections import Counter
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from evolutionary.island import Island
from evolutionary.member import Member
from shared.save import path_decorator


def _default_param_labels() -> List[str]:
    labels: List[str] = []
    for decision_name in Member._DECISION_NAMES:
        labels.extend(Member._parameter_name_dict[decision_name])
    return labels


class Analyzer:
    """Single-round inspection and emergent-pattern analysis for an evolutionary Island."""

    def __init__(self, island: Island) -> None:
        self.island = island
        self.path: Optional[str] = None
        # Keep legacy analyses intact. In the minimal model, neutral storage
        # positions would otherwise appear as unexplained behavioral diversity.
        cfg = self.island.config
        inactive = cfg.inactive_input_indices() if cfg.direct_memory_only else ()
        width = len(Member._DECISION_INPUT_NAMES)
        self.active_inputs = [i for i in range(width) if i not in inactive]
        self.active_genes = [i for i in range(width * len(Member._DECISION_NAMES))
                             if i % width in self.active_inputs]
        labels = _default_param_labels()
        self.param_label_list = [labels[i] for i in self.active_genes]
        self.expected_dim = len(self.active_genes)
        self.pca_components: Optional[np.ndarray] = None
        self.monster_array: np.ndarray = np.empty((0, self.expected_dim))
        if self.island.current_members:
            self.param_transform()

    # ── Gene matrix & lightweight emergent-order statistics ──────────────────

    def param_transform(self) -> np.ndarray:
        """Stack every living member's 5 decision gene vectors into an (N, expected_dim) matrix."""
        if not self.island.current_members:
            self.monster_array = np.empty((0, self.expected_dim))
            return self.monster_array
        self.monster_array = np.vstack(
            [member.genome_vector()[self.active_genes] for member in self.island.current_members]
        )
        return self.monster_array

    def gene_variance(self) -> Dict[str, float]:
        """Mean variance of gene weights per decision type (tracks evolutionary convergence)."""
        if not self.island.current_members:
            return {name: 0.0 for name in Member._DECISION_NAMES}
        out: Dict[str, float] = {}
        for name in Member._DECISION_NAMES:
            mat = np.vstack([m._ensure_parameter_length(name) for m in self.island.current_members])
            out[name] = float(np.mean(np.var(mat[:, self.active_inputs], axis=0)))
        return out

    def color_clusters(self) -> Dict[str, Any]:
        """Count color groups, which record a single line of descent in minimal worlds."""
        counts = Counter(
            tuple(int(c) for c in m._current_color) for m in self.island.current_members
        )
        sizes = sorted(counts.values(), reverse=True)
        total = sum(sizes)
        return {
            "num_groups": len(sizes),
            "largest_group_size": sizes[0] if sizes else 0,
            "largest_group_share": (sizes[0] / total) if total > 0 else 0.0,
            "group_sizes": sizes,
        }

    def clear_adjacency(self, refresh: bool = False) -> Dict[int, List[int]]:
        """Build a zero-dependency adjacency map (`surviver_id -> [target_surviver_id, ...]`).

        By default (`refresh=False`), reads cached `member.current_clear_list` without
        calling `_get_neighbors`, leaving `island._rng` completely untouched.
        """
        adj: Dict[int, List[int]] = {}
        for member in self.island.current_members:
            if refresh:
                self.island._get_neighbors(member, backend="inner product")
            neighbors: List[int] = []
            seen = set()
            for target_id in member.current_clear_list:
                if 0 <= target_id < len(self.island.all_members):
                    target = self.island.all_members[target_id]
                    if target.surviver_id is not None and target.surviver_id not in seen:
                        seen.add(target.surviver_id)
                        neighbors.append(int(target.surviver_id))
            adj[int(member.surviver_id)] = neighbors
        return adj

    def clear_graph(self, refresh: bool = False):
        """Build a NetworkX directed graph of passage-clearance relationships."""
        import networkx as nx

        adj = self.clear_adjacency(refresh=refresh)
        graph = nx.DiGraph()
        for src, targets in adj.items():
            graph.add_node(src)
            for dst in targets:
                graph.add_edge(src, dst)
        return graph

    def clear_degree(self, refresh: bool = False):
        return self.clear_graph(refresh=refresh).degree()

    # ── Clustering, PCA & optional audio/visual diagnostics ──────────────────

    def k_means_cluster(self, n_clusters: int = 3, elbow: bool = False):
        from sklearn.cluster import KMeans

        kmeans = KMeans(n_clusters=n_clusters, random_state=0)
        self.clusters = kmeans.fit(self.monster_array)

        self.ranked_label_value_match = []
        label_ranking = np.argsort(self.clusters.cluster_centers_, axis=1)
        value_ranked = np.sort(self.clusters.cluster_centers_, axis=1)
        for j in range(n_clusters):
            param_label_list_ranked = [self.param_label_list[i] for i in label_ranking[j]]
            self.ranked_label_value_match.append(list(zip(param_label_list_ranked, value_ranked[j])))

        if elbow:
            import matplotlib.pyplot as plt

            max_k = min(20, max(2, len(self.monster_array)))
            wcss = []
            for k in range(1, max_k):
                km = KMeans(n_clusters=k, random_state=0).fit(self.monster_array)
                wcss.append(km.inertia_)
            plt.plot(range(1, max_k), wcss)
            plt.xlabel("Number of Clusters (k)")
            plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
            plt.title("Elbow Method")
            plt.show()

        return self.clusters

    def plot_centers(self) -> None:
        import matplotlib.pyplot as plt

        df = pd.DataFrame(
            {
                f"param_set{i + 1}": dict(pairs)
                for i, pairs in enumerate(self.ranked_label_value_match)
            }
        )
        df["average"] = df.mean(axis=1)
        df = df.sort_values("average").drop(columns="average")
        _, ax = plt.subplots(figsize=(30, 4))
        df.plot(ax=ax, kind="bar")
        plt.grid()
        plt.show()

    def decision_tree(self):
        import matplotlib.pyplot as plt
        from sklearn.tree import DecisionTreeClassifier, plot_tree

        if not hasattr(self, "clusters"):
            self.k_means_cluster()
        dt_classifier = DecisionTreeClassifier(random_state=0)
        dt_classifier.fit(self.monster_array, self.clusters.labels_)
        self.dt_classifier = dt_classifier

        plt.figure(figsize=(30, 15))
        plot_tree(self.dt_classifier, filled=True, feature_names=self.param_label_list)
        plt.title("Decision Tree")
        plt.show()
        return dt_classifier

    def heir_cluster(self):
        import matplotlib.pyplot as plt
        import scipy.cluster.hierarchy as sch

        linkage_matrix = sch.linkage(self.monster_array, method="ward")
        plt.figure(figsize=(10, 6))
        sch.dendrogram(linkage_matrix)
        plt.xlabel("Samples")
        plt.ylabel("Distance")
        plt.title("Dendrogram")
        plt.show()
        return linkage_matrix

    def create_label_list(self) -> List[int]:
        return [member.id for member in self.island.current_members]

    def pca(self, three_d: bool = False, cluster: bool = False, n_clusters: int = 3) -> np.ndarray:
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA

        if self.pca_components is None:
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(self.monster_array)
            self.pca_components = pca.components_
        else:
            pca_result = self.monster_array @ self.pca_components.T

        plt.figure(figsize=(10, 6))
        if cluster:
            self.k_means_cluster(n_clusters)
            plt.scatter(pca_result[:, 0], pca_result[:, 1], c=self.clusters.labels_)
        else:
            plt.scatter(pca_result[:, 0], pca_result[:, 1])

        for i, label in enumerate(self.create_label_list()):
            plt.annotate(label, (pca_result[i, 0], pca_result[i, 1]))

        plt.xlabel("Component 1")
        plt.ylabel("Component 2")
        plt.title(f"Mapping onto a 2-D Space - Round {self.island.current_round}")
        if self.path is None:
            plt.show()
        else:
            directory = os.path.dirname(self.path)
            os.makedirs(f"{directory}/pca_chart", exist_ok=True)
            plt.savefig(f"{directory}/pca_chart/pca_chart_{self.island.current_round}.png")
            plt.close()

        if three_d:
            pca_3d = PCA(n_components=3)
            pca_3d_result = pca_3d.fit_transform(self.monster_array)
            fig = plt.figure()
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(pca_3d_result[:, 0], pca_3d_result[:, 1], pca_3d_result[:, 2])
            ax.set_xlabel("Component 1")
            ax.set_ylabel("Component 2")
            ax.set_zlabel("Component 3")
            plt.show()

        return pca_result

    def musify(self) -> None:
        import librosa
        from scipy.io.wavfile import write

        audio = librosa.feature.inverse.mel_to_audio(self.monster_array)
        audio = librosa.util.normalize(audio)
        sr = 44100
        if self.path is None:
            write(f"{self.island.current_round}.wav", sr, audio)
        else:
            directory = os.path.dirname(self.path)
            os.makedirs(f"{directory}/wav", exist_ok=True)
            write(f"{directory}/wav/{self.island.current_round}.wav", sr, audio)

    @classmethod
    def load_from_pickle(cls, path: str) -> "Analyzer":
        island = Island.load_from_pickle(path)
        obj = cls(island)
        obj.path = path
        directory = os.path.dirname(obj.path)
        if directory:
            os.makedirs(f"{directory}/pca_chart/", exist_ok=True)
        return obj

    # ── Member tabular exports ───────────────────────────────────────────────

    def look_for_current_member(self, member: Union[Member, int]) -> Optional[Member]:
        target_id = member.id if isinstance(member, Member) else int(member)
        for target in self.island.current_members:
            if target_id == target.id:
                return target
        return None

    def member_exist(self, member: Union[Member, int]) -> bool:
        return self.look_for_current_member(member) is not None

    def member_row(self, member: Union[Member, int]) -> pd.DataFrame:
        member_obj = self.look_for_current_member(member)
        if member_obj is None:
            raise ValueError("Member not found")
        info_df = member_obj.save_to_row()
        info_df["round"] = [self.island.current_round]
        return info_df

    def all_member_info(self) -> pd.DataFrame:
        if not self.island.current_members:
            return pd.DataFrame()
        return pd.concat(
            [self.member_row(m) for m in self.island.current_members],
            axis=0,
        )

    def round_info(self) -> Dict[str, pd.DataFrame]:
        info = pd.DataFrame({
            "round": [self.island.current_round],
            "population": [self.island.current_member_num],
        })
        df = self.all_member_info()
        return {
            "info": info,
            "mean": pd.DataFrame(df.mean(0, numeric_only=True)).transpose(),
            "std": pd.DataFrame(df.std(0, numeric_only=True)).transpose(),
            "quartile 1/4": pd.DataFrame(df.quantile(0.25, 0, numeric_only=True)).transpose(),
            "quartile 2/4": pd.DataFrame(df.quantile(0.5, 0, numeric_only=True)).transpose(),
            "quartile 3/4": pd.DataFrame(df.quantile(0.75, 0, numeric_only=True)).transpose(),
        }


class Tracer:
    """Multi-round trajectory analyzer across saved evolutionary Island snapshots."""

    def __init__(self, island_list: List[Island]) -> None:
        sorted_island_list = sorted(island_list, key=lambda island: island.current_round)
        self.analyzer_list = [Analyzer(island) for island in sorted_island_list]
        self.path: Optional[str] = None
        self.chosen_pca_components: Optional[np.ndarray] = None

    @classmethod
    def load_from_pickle_folder(
        cls,
        path: str,
        lower_round: float = -np.inf,
        upper_round: float = np.inf,
    ) -> "Tracer":
        path = path_decorator(path)
        files = os.listdir(path)
        analyzers: List[Analyzer] = []
        for file in files:
            if not (file.endswith(".pkl") or file.endswith(".island")):
                continue
            stem = os.path.splitext(file)[0]
            try:
                round_idx = int(stem)
            except ValueError:
                continue
            if lower_round <= round_idx <= upper_round:
                analyzers.append(Analyzer.load_from_pickle(path + file))

        analyzers.sort(key=lambda a: a.island.current_round)
        obj = cls([])
        obj.analyzer_list = analyzers
        obj.path = path
        return obj

    def relevant_episode(self, member: Union[Member, int]) -> "Tracer":
        return Tracer([a.island for a in self.analyzer_list if a.member_exist(member)])

    def analyzer_by_round(self, round_num: int) -> Optional[Analyzer]:
        for analyzer in self.analyzer_list:
            if analyzer.island.current_round == round_num:
                return analyzer
        return None

    def pca_for_all(self, three_d: bool = False) -> None:
        for analyzer in self.analyzer_list:
            analyzer.pca(cluster=True, three_d=three_d)

    def pca_choose_components(self, round_num: int) -> None:
        ref = self.analyzer_by_round(round_num)
        if ref is None:
            raise ValueError(f"Round {round_num} not found in Tracer")
        self.chosen_pca_components = ref.pca_components
        for analyzer in self.analyzer_list:
            analyzer.pca_components = self.chosen_pca_components

    def member_history(self, member: Union[Member, int]) -> pd.DataFrame:
        rows = [a.member_row(member) for a in self.analyzer_list if a.member_exist(member)]
        if not rows:
            raise ValueError("Member not found")
        return pd.concat(rows, axis=0)

    def all_member_summary_history(self) -> Dict[str, pd.DataFrame]:
        if not self.analyzer_list:
            return {}
        all_info_dict = self.analyzer_list[0].round_info()
        for analyzer in self.analyzer_list[1:]:
            new_info_dict = analyzer.round_info()
            for key, df in all_info_dict.items():
                all_info_dict[key] = pd.concat([df, new_info_dict[key]], axis=0)
        index = np.array([ana.island.current_round for ana in self.analyzer_list])
        return {key: df.set_index(index) for key, df in all_info_dict.items()}

    def land_animation(self, show_id: bool = False) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Slider

        fig, axs = plt.subplots(1, 2, figsize=(10, 7))
        self.analyzer_list[0].island.land.plot(axs, show_id=show_id)
        fig.subplots_adjust(bottom=0.25)

        step = (
            self.analyzer_list[1].island.current_round - self.analyzer_list[0].island.current_round
            if len(self.analyzer_list) > 1
            else 1
        )
        ax_round = fig.add_axes([0.25, 0.1, 0.65, 0.03])
        round_slider = Slider(
            ax=ax_round,
            label="round",
            valmin=self.analyzer_list[0].island.current_round,
            valmax=self.analyzer_list[-1].island.current_round,
            valinit=self.analyzer_list[0].island.current_round,
            valstep=step,
        )

        def update(_val):
            axs[0].cla()
            axs[1].cla()
            analyzer = self.analyzer_by_round(int(round_slider.val))
            if analyzer is not None:
                analyzer.island.land.plot(axs, show_id=show_id)
            fig.canvas.draw_idle()

        round_slider.on_changed(update)
        plt.show()
