
import numpy as np

def calculate_effective_effort(paper_idx, already_read_indices, 
                               difficulty, importance, citation_matrix):
    """
    Calculate effective effort for reading ONE paper.
    """
    
    # Get the paper's initial difficulty
    initial_difficulty = difficulty[paper_idx]
    
    # Calculate citation benefit
    # Count how many papers this paper cites that we've already read
    cited_papers = citation_matrix[paper_idx]  # Papers that paper_idx cites
    
    # How many of those cited papers are in already_read
    count_citations_read = 0
    for j in range(len(cited_papers)):
        if cited_papers[j] == 1 and j in already_read_indices:
            count_citations_read += 1
    
    citation_benefit = initial_difficulty * 0.20 * count_citations_read
    
    # Calculate effective effort
    # Clamp citation benefit to not exceed initial difficulty (no negative effort)
    effective_difficulty = max(0, initial_difficulty - citation_benefit)
    effective_effort = effective_difficulty * importance[paper_idx]
    
    return effective_effort


def calculate_total_effort(order, difficulty, importance, citation_matrix):
    """
    Calculate TOTAL effort for reading papers in a given order.
    """
    
    total_effort = 0
    already_read = set()  # Keep track of papers read so far
    
    for paper_idx in order:
        # Calculate effort for this paper given what we've read
        effort = calculate_effective_effort(
            paper_idx, 
            already_read, 
            difficulty, 
            importance, 
            citation_matrix
        )
        
        total_effort += effort
        already_read.add(paper_idx)  # Mark this paper as read
    
    return total_effort


def calculate_effort_breakdown(order, difficulty, importance, citation_matrix):
    efforts = []
    already_read = set()
    
    for paper_idx in order:
        effort = calculate_effective_effort(
            paper_idx, 
            already_read, 
            difficulty, 
            importance, 
            citation_matrix
        )
        efforts.append((paper_idx, effort))
        already_read.add(paper_idx)
    
    return efforts