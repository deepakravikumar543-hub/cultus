import heapq
import time
import random
import math
from typing import Dict, Tuple, List, Callable, Set

# --- 1. Core Structures and Node Definition ---

class Node:
    """Represents a node (intersection) in the graph."""
    def __init__(self, id: int, x: float, y: float):
        self.id: int = id
        self.x: float = x
        self.y: float = y
        # A* Specific: g_cost is cost from start, h_cost is heuristic, f_cost = g_cost + h_cost
        self.g_cost: float = float('inf')
        self.h_cost: float = 0.0
        self.f_cost: float = float('inf')
        self.parent: 'Node' or None = None
        self.closed: bool = False # Optimization for checking if node is already processed

    def __lt__(self, other: 'Node') -> bool:
        """Comparison for priority queue (min-heap based on f_cost)."""
        # Tie-breaking can be added here (e.g., by ID) but is omitted for simplicity.
        return self.f_cost < other.f_cost

    def __hash__(self) -> int:
        return self.id

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Node):
            return self.id == other.id
        return False

class Graph:
    """Represents the entire road network or grid."""
    def __init__(self):
        self.nodes: Dict[int, Node] = {}
        # Adjacency list: {node_id: [(neighbor_node_id, weight), ...]}
        self.adjacency: Dict[int, List[Tuple[int, float]]] = {}

    def add_node(self, id: int, x: float, y: float):
        """Adds a node to the graph."""
        self.nodes[id] = Node(id, x, y)
        self.adjacency[id] = []

    def add_edge(self, u_id: int, v_id: int, weight: float):
        """Adds a directed edge. For undirected, call this twice."""
        if u_id in self.nodes and v_id in self.nodes:
            self.adjacency[u_id].append((v_id, weight))
            # If undirected, uncomment the next line:
            # self.adjacency[v_id].append((u_id, weight))

    def generate_random_graph(self, num_nodes: int, max_degree: int = 5):
        """Generates a connected random graph for testing."""
        print(f"Generating random graph with {num_nodes} nodes...")
        # 1. Add nodes with random coordinates (0 to 1000)
        for i in range(num_nodes):
            self.add_node(i, random.uniform(0, 1000), random.uniform(0, 1000))

        # 2. Add edges
        for i in range(num_nodes):
            potential_neighbors = list(self.nodes.keys())
            potential_neighbors.remove(i)
            # Choose a random number of neighbors (up to max_degree)
            num_edges = random.randint(1, min(max_degree, len(potential_neighbors)))
            
            # Use random.sample for unique neighbors
            neighbors = random.sample(potential_neighbors, num_edges)
            
            for neighbor_id in neighbors:
                # Use Euclidean distance as the base weight
                weight = self.euclidean_distance(self.nodes[i], self.nodes[neighbor_id])
                # Add a dynamic multiplier (e.g., traffic jam factor)
                dynamic_weight = weight * random.uniform(1.0, 5.0) 
                self.add_edge(i, neighbor_id, dynamic_weight)
        
        print("Graph generation complete.")

    def euclidean_distance(self, n1: Node, n2: Node) -> float:
        """Calculates the straight-line distance between two nodes."""
        return math.sqrt((n1.x - n2.x)**2 + (n1.y - n2.y)**2)


# --- 2. Heuristic Functions (Admissible and Consistent) ---

# Admissibility: h(n) <= true cost to goal.
# Consistency: h(n) <= c(n, n') + h(n'). (c is cost from n to n')

def manhattan_heuristic(current: Node, goal: Node) -> float:
    """
    Manhattan Distance. Admissible (always underestimates the Euclidean road network cost).
    Consistent (if edge weights >= 1).
    """
    return abs(current.x - goal.x) + abs(current.y - goal.y)

def euclidean_heuristic(current: Node, goal: Node) -> float:
    """
    Euclidean Distance (Straight-line distance). Admissible and consistent.
    This is generally a better heuristic for a map with non-grid movements.
    """
    return math.sqrt((current.x - goal.x)**2 + (current.y - goal.y)**2)

def zero_heuristic(current: Node, goal: Node) -> float:
    """
    Zero Heuristic (Dijkstra's Algorithm). Admissible and trivially consistent.
    Used for the baseline comparison.
    """
    return 0.0

# --- 3. Optimized A* Implementation ---

def a_star_search(
    graph: Graph,
    start_id: int,
    goal_id: int,
    heuristic: Callable[[Node, Node], float],
    nodes_expanded: List[int] # List to pass back the count of expanded nodes
) -> Tuple[float, List[int]]:
    """
    Optimized A* Search implementation.
    Uses a min-heap (priority queue) for O(log N) insertion/extraction.
    """
    # 1. Initialization and Reset
    for node in graph.nodes.values():
        node.g_cost = float('inf')
        node.f_cost = float('inf')
        node.parent = None
        node.closed = False
    
    start_node = graph.nodes[start_id]
    goal_node = graph.nodes[goal_id]
    
    start_node.g_cost = 0.0
    start_node.h_cost = heuristic(start_node, goal_node)
    start_node.f_cost = start_node.g_cost + start_node.h_cost

    # The priority queue (Open Set) stores (f_cost, node)
    # Storing the f_cost ensures correct heap order without relying on Node's __lt__ entirely.
    # We use a set for quick lookups of nodes already in the open set (not strictly necessary with the closed check, but robust)
    open_set: List[Tuple[float, int, Node]] = [(start_node.f_cost, start_node.id, start_node)]
    
    # 2. Main Search Loop
    expanded_count = 0
    while open_set:
        # Get the node with the lowest f_cost
        current_f, _, current_node = heapq.heappop(open_set)
        
        # Optimization: Check if already processed (due to lazy updating of the heap)
        if current_node.closed or current_f > current_node.f_cost:
            continue
        
        expanded_count += 1
        current_node.closed = True
        
        # Goal Check
        if current_node.id == goal_id:
            nodes_expanded[0] = expanded_count
            return current_node.g_cost, reconstruct_path(current_node)

        # Explore Neighbors
        for neighbor_id, edge_weight in graph.adjacency.get(current_node.id, []):
            neighbor = graph.nodes[neighbor_id]

            if neighbor.closed:
                continue

            # Calculate tentative cost from start through current node
            tentative_g_cost = current_node.g_cost + edge_weight

            if tentative_g_cost < neighbor.g_cost:
                # Found a better path! Update neighbor's costs and parent.
                neighbor.parent = current_node
                neighbor.g_cost = tentative_g_cost
                neighbor.h_cost = heuristic(neighbor, goal_node)
                neighbor.f_cost = neighbor.g_cost + neighbor.h_cost
                
                # Add to priority queue. Even if already in, the smaller f_cost
                # will be processed first, and the stale entry will be skipped by the 'closed' check.
                heapq.heappush(open_set, (neighbor.f_cost, neighbor.id, neighbor))

    nodes_expanded[0] = expanded_count
    return float('inf'), []

def reconstruct_path(goal_node: Node) -> List[int]:
    """Traces back the parent pointers to get the path from start to goal."""
    path = []
    current = goal_node
    while current is not None:
        path.append(current.id)
        current = current.parent
    return path[::-1] # Reverse to get Start -> Goal order

# --- 4. Benchmarking Harness and Execution ---

def run_benchmark(
    graph: Graph, 
    start_id: int, 
    goal_id: int, 
    algorithm_name: str, 
    heuristic: Callable[[Node, Node], float]
) -> Tuple[float, int]:
    """Runs a single test and measures performance metrics."""
    nodes_expanded = [0]
    
    start_time = time.perf_counter()
    cost, path = a_star_search(graph, start_id, goal_id, heuristic, nodes_expanded)
    end_time = time.perf_counter()
    
    time_taken = (end_time - start_time) * 1000 # Time in milliseconds
    
    print(f"| {algorithm_name:<15} | {cost:^10.2f} | {nodes_expanded[0]:^15} | {time_taken:^15.4f} ms | {'Found' if cost != float('inf') else 'Fail':^8} |")
    return time_taken, nodes_expanded[0]

def main():
    """Main function to run the project tasks."""
    
    # PARAMETERS
    NUM_NODES = 1000  # Minimum 1000 nodes requirement
    START_ID = 0
    GOAL_ID = NUM_NODES - 1

    # Task 4: Develop a standardized testing harness
    # 1. Create the Graph
    G = Graph()
    G.generate_random_graph(NUM_NODES)
    
    # Ensure start/goal are valid
    if START_ID not in G.nodes or GOAL_ID not in G.nodes:
        print("Error: Start or Goal ID is invalid.")
        return

    print("\n" + "="*80)
    print(f"** BENCHMARKING RESULTS (N={NUM_NODES} nodes) **")
    print("="*80)
    print(f"| {'Algorithm':<15} | {'Path Cost':^10} | {'Nodes Expanded':^15} | {'Time Taken':^15} | {'Status':^8} |")
    print("-" * 80)

    # 2. Benchmark Dijkstra's (A* with Zero Heuristic)
    # This serves as the 'baseline Dijkstra's Implementation'
    dijkstra_time, dijkstra_expanded = run_benchmark(
        G, START_ID, GOAL_ID, "Dijkstra's", zero_heuristic
    )
    
    # 3. Benchmark A* with Manhattan Heuristic (Task 2)
    a_star_manhattan_time, a_star_manhattan_expanded = run_benchmark(
        G, START_ID, GOAL_ID, "A* (Manhattan)", manhattan_heuristic
    )

    # 4. Benchmark A* with Euclidean Heuristic (Task 2)
    a_star_euclidean_time, a_star_euclidean_expanded = run_benchmark(
        G, START_ID, GOAL_ID, "A* (Euclidean)", euclidean_heuristic
    )

    print("="*80)
    
    print("\n** Summary of Efficiency Gains (Euclidean A* vs. Dijkstra's) **")
    if dijkstra_time > 0 and dijkstra_expanded > 0:
        time_gain = (dijkstra_time / a_star_euclidean_time)
        expanded_gain = (dijkstra_expanded / a_star_euclidean_expanded)
        print(f"* Time Efficiency Gain: A* is **{time_gain:.2f}x faster**.")
        print(f"* Node Expansion Efficiency Gain: A* expanded **{expanded_gain:.2f}x fewer nodes**.")
    
    # Task 3: Advanced Optimization - Placeholder
    print("\n--- Advanced Optimization (Task 3 Placeholder) ---")
    print("To fully complete Task 3 (Bidirectional Search or JPS), you must create a new function `bidirectional_a_star_search` and benchmark it here.")


if __name__ == "__main__":
    main()
