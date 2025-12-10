import numpy as np
import networkx as nx
from collections import defaultdict, deque
import random

class CORAExtractor:
    """
    Extracts a 100-paper subgraph from CORA dataset for reading order optimization.
    """

    def __init__(self, content_file, cites_file):
        self.content_file = content_file
        self.cites_file = cites_file

        # Data structures
        self.citations = defaultdict(list)  # paper -> papers it cites (outgoing edges)
        self.cited_by = defaultdict(list)   # paper -> papers that cite it (incoming edges)
        self.paper_metadata = {}            # paper -> class label
        self.all_papers = set()             # all paper IDs in dataset

    def load_data(self):
        print("Loading CORA dataset...")

        # Parse .content file: paper_id word_0 word_1 ... word_N class_label
        with open(self.content_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                paper_id = parts[0]
                class_label = parts[-1]  # Last column is the class

                self.paper_metadata[paper_id] = {
                    'class': class_label
                }
                self.all_papers.add(paper_id)

        print(f"Loaded {len(self.all_papers)} papers")

        # Parse .cites file: cited_paper_id citing_paper_id
        # Format means: "citing_paper cites cited_paper"
        citation_count = 0
        with open(self.cites_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 2:
                    continue

                cited_paper = parts[0]   # The prerequisite paper
                citing_paper = parts[1]  # The paper that depends on it

                # Only keep citations between papers that exist in content file
                if cited_paper in self.all_papers and citing_paper in self.all_papers:
                    # citing_paper CITES cited_paper
                    # So: cited_paper is a prerequisite for citing_paper
                    self.citations[citing_paper].append(cited_paper)
                    self.cited_by[cited_paper].append(citing_paper)
                    citation_count += 1

        print(f"Loaded {citation_count} citations")
        if len(self.all_papers) > 0:
            print(f"Average citations per paper: {citation_count / len(self.all_papers):.2f}")
        else:
            print("No papers loaded, cannot calculate average citations.")

    def extract_subgraph_bfs(self, seed_paper=None, target_size=100, max_attempts=10):
        """
        Extract 100 papers using BFS expansion from a seed paper.

        """

        for attempt in range(max_attempts):
            print(f"\nAttempt {attempt + 1} to extract connected subgraph...")

            # Choose seed paper
            if seed_paper is None:
                if not self.all_papers:
                    raise Exception("No papers available to choose a seed from. Check data loading.")
                seed = random.choice(list(self.all_papers))
            else:
                seed = seed_paper

            if seed not in self.paper_metadata:
                 print(f"Seed paper {seed} not found in metadata. Trying different seed...")
                 seed_paper = None
                 continue

            print(f"Starting BFS from seed paper: {seed} (class: {self.paper_metadata[seed]['class']})")

            # BFS data structures
            selected_papers = set([seed])
            queue = deque([seed])
            visited = set([seed])

            # BFS expansion
            while len(selected_papers) < target_size and queue:
                current = queue.popleft()

                # Explore papers cited by current (prerequisites)
                for cited_paper in self.citations[current]:
                    if cited_paper not in visited and cited_paper in self.all_papers:
                        visited.add(cited_paper)
                        selected_papers.add(cited_paper)
                        queue.append(cited_paper)

                        if len(selected_papers) >= target_size:
                            break

                if len(selected_papers) >= target_size:
                    break

                # Explore papers that cite current (dependent work)
                for citing_paper in self.cited_by[current]:
                    if citing_paper not in visited and citing_paper in self.all_papers:
                        visited.add(citing_paper)
                        selected_papers.add(citing_paper)
                        queue.append(citing_paper)

                        if len(selected_papers) >= target_size:
                            break

                if len(selected_papers) >= target_size:
                    break

            # Check if we got enough papers
            if len(selected_papers) < target_size:
                print(f"Only found {len(selected_papers)} papers. Trying different seed...")
                seed_paper = None  # Try random seed next time
                continue

            # Trim to exactly target_size if we overshot
            selected_papers = set(list(selected_papers)[:target_size])

            # Check weak connectivity
            if self._is_weakly_connected(selected_papers):
                print(f"✓ Successfully extracted {len(selected_papers)} weakly connected papers!")
                return list(selected_papers)
            else:
                print(f"✗ Papers are not weakly connected. Trying different seed...")
                seed_paper = None  # Try random seed next time

        raise Exception(f"Failed to extract weakly connected subgraph after {max_attempts} attempts")

    def _is_weakly_connected(self, papers):
        """
        Check if the selected papers form a weakly connected component.
        """
        if not papers:
            return False

        # Start from arbitrary paper
        start = next(iter(papers))
        visited = set([start])
        queue = deque([start])

        # BFS ignoring edge direction
        while queue:
            current = queue.popleft()

            # Check all neighbors (both directions)
            # Papers this one cites
            for neighbor in self.citations[current]:
                if neighbor in papers and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

            # Papers that cite this one
            for neighbor in self.cited_by[current]:
                if neighbor in papers and neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        # If we visited all papers, it's weakly connected
        is_connected = len(visited) == len(papers)
        print(f"Connectivity check: visited {len(visited)}/{len(papers)} papers")
        return is_connected

    def build_citation_matrix(self, selected_papers):
        """
        Build 100x100 adjacency matrix for the selected papers.

        MATRIX MEANING:
        citation_matrix[i][j] = 1 means paper_i CITES paper_j
        In other words: paper_j is a PREREQUISITE for paper_i
        """
        n = len(selected_papers)
        matrix = np.zeros((n, n), dtype=int)

        # Create paper_id -> index mapping
        paper_to_idx = {paper: idx for idx, paper in enumerate(selected_papers)}

        # Fill matrix
        for i, paper_i in enumerate(selected_papers):
            for cited_paper in self.citations[paper_i]:
                if cited_paper in paper_to_idx:
                    j = paper_to_idx[cited_paper]
                    matrix[i][j] = 1  # paper_i cites paper_j

        # Statistics
        total_citations = np.sum(matrix)
        avg_citations = total_citations / n
        print(f"\nCitation Matrix Statistics:")
        print(f"- Total internal citations: {total_citations}")
        print(f"- Average citations per paper: {avg_citations:.2f}")
        print(f"- Papers with no citations in set: {np.sum(np.sum(matrix, axis=1) == 0)}")
        print(f"- Papers cited by no one in set: {np.sum(np.sum(matrix, axis=0) == 0)}")

        return matrix, paper_to_idx

    def compute_difficulty_scores(self, selected_papers, citation_matrix):
        """
        Compute Initial Difficulty Score (1-10) for each paper.

        RATIONALE:
        - Papers that cite many others (high out-degree) are more complex
        - Papers cited by many (high in-degree) are often foundational (lower difficulty)

        """
        n = len(selected_papers)

        # Calculate degrees
        out_degrees = np.sum(citation_matrix, axis=1)  # How many each paper cites
        in_degrees = np.sum(citation_matrix, axis=0)   # How many cite each paper

        mean_out = np.mean(out_degrees)
        mean_in = np.mean(in_degrees)

        # Compute difficulty
        difficulty = np.zeros(n)
        for i in range(n):
            diff = 5.0  # Base difficulty
            diff += 0.5 * (out_degrees[i] - mean_out)  # More citations = harder
            diff -= 0.3 * (in_degrees[i] - mean_in)    # More cited = more foundational

            # Clamp to [1, 10]
            difficulty[i] = max(1.0, min(10.0, diff))

        print(f"\nDifficulty Scores:")
        print(f"- Mean: {np.mean(difficulty):.2f}")
        print(f"- Std: {np.std(difficulty):.2f}")
        print(f"- Min: {np.min(difficulty):.2f}, Max: {np.max(difficulty):.2f}")

        return difficulty

    def compute_importance_scores(self, selected_papers, citation_matrix):
        """
        Compute Importance Score (1-5) for each paper.

        RATIONALE:
        Use PageRank to identify influential papers in the citation network.
        Papers cited by important papers are themselves important.

        """
        # Build directed graph
        G = nx.DiGraph()
        n = len(selected_papers)

        for i in range(n):
            G.add_node(i)

        for i in range(n):
            for j in range(n):
                if citation_matrix[i][j] == 1:
                    G.add_edge(i, j)  # i cites j

        # Compute PageRank
        try:
            pagerank = nx.pagerank(G)
            scores = np.array([pagerank[i] for i in range(n)])

            # Normalize to [1, 5]
            min_pr = np.min(scores)
            max_pr = np.max(scores)

            if max_pr - min_pr > 0:
                importance = 1 + 4 * (scores - min_pr) / (max_pr - min_pr)
            else:
                importance = np.ones(n) * 3  # All equal importance

        except:
            # Fallback: use in-degree
            print("PageRank failed, using in-degree for importance")
            in_degrees = np.sum(citation_matrix, axis=0)
            min_deg = np.min(in_degrees)
            max_deg = np.max(in_degrees)

            if max_deg - min_deg > 0:
                importance = 1 + 4 * (in_degrees - min_deg) / (max_deg - min_deg)
            else:
                importance = np.ones(n) * 3

        print(f"\nImportance Scores:")
        print(f"- Mean: {np.mean(importance):.2f}")
        print(f"- Std: {np.std(importance):.2f}")
        print(f"- Min: {np.min(importance):.2f}, Max: {np.max(importance):.2f}")

        return importance

    def extract_complete_dataset(self, seed_paper=None, target_size=100):
        """
        Main method: Extract complete dataset for reading order optimization.

        """
        print("="*60)
        print("CORA Dataset Extraction for Reading Order Optimization")
        print("="*60)

        # Load data
        self.load_data()

        # subgraph
        selected_papers = self.extract_subgraph_bfs(seed_paper, target_size)
        # Build citation matrix
        citation_matrix, paper_to_idx = self.build_citation_matrix(selected_papers)
        # Compute difficulty scores
        difficulty_scores = self.compute_difficulty_scores(selected_papers, citation_matrix)
        # Compute importance scores
        importance_scores = self.compute_importance_scores(selected_papers, citation_matrix)

        print("\n" + "="*60)
        print("Extraction Complete!")
        print("="*60)

        return {
            'citation_matrix': citation_matrix,
            'difficulty_scores': difficulty_scores,
            'importance_scores': importance_scores,
            'paper_list': selected_papers,
            'paper_to_idx': paper_to_idx,
            'paper_metadata': {pid: self.paper_metadata[pid] for pid in selected_papers}
        }


# Example usage
if __name__ == "__main__":
    # Initialize extractor
    extractor = CORAExtractor(
        content_file='/content/cora.content',  
        cites_file='/content/cora.cites'       
    )

    # Extract dataset
    dataset = extractor.extract_complete_dataset(target_size=100)
    np.save('citation_matrix.npy', dataset['citation_matrix'])
    np.save('difficulty_scores.npy', dataset['difficulty_scores'])
    np.save('importance_scores.npy', dataset['importance_scores'])

    print("\nDataset saved!")