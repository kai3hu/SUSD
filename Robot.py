import numpy as np
import matplotlib.pyplot as plt
import random

class robot:
    def __init__(self, x, y, id=None):
        self.id = id
        self.x = x
        self.y = y
        self.position = np.array([x, y])
        self.speed = np.array([0, 0])
        self.direction = 0
        self.destination = None
        self.path = []
        self.neighbors = []
        self.pca_center = np.array([x, y], dtype=float)
        self.pca_covariance = np.zeros((2, 2), dtype=float)
        self.pca_q = np.array([1.0, 0.0], dtype=float)
        self.pca_n = np.array([0.0, 1.0], dtype=float)

    def build_group(self, group_size):
        gp=group(group_size)
        distance = 50  # Fixed distance between neighbors
        
        
        for i in range(group_size):
            x = self.x + (i % 2) * distance
            y = self.y + (i // 2) * distance
            new_robot = robot(x, y, id=i)
            gp.group.append(new_robot)

        # Define the sensing range for each agent
        sensing_range = 100  # Adjust this value as needed

        # Create an undirected graph G=(U,E)
        U = gp.group  # Node set U
        E = set()  # Edge set E

        # Determine edges based on sensing range and neighbor limit
        for i, agent_i in enumerate(U):
            distances = [(j, np.linalg.norm(np.array(agent_i.position) - np.array(agent_j.position)))
                         for j, agent_j in enumerate(U) if i != j]
            distances.sort(key=lambda x: x[1])
            
            # Connect to 2-3 nearest neighbors within sensing range
            for j, dist in distances[:3]:
                if dist <= sensing_range:
                    E.add((i, j))
                    E.add((j, i))  # Undirected graph, so add both directions

        # Assign neighbors based on the graph
        for i, agent in enumerate(U):
            agent.neighbors = [U[j] for j in range(len(U)) if (i, j) in E]

        # Ensure the graph is connected
        def dfs(node, visited):
            visited.add(node)
            for neighbor in U[node].neighbors:
                neighbor_index = U.index(neighbor)
                if neighbor_index not in visited:
                    dfs(neighbor_index, visited)

        visited = set()
        dfs(0, visited)

        if len(visited) != len(U):
            print("Warning: The graph is not connected. Adjusting connections...")
            # Connect disconnected components
            unvisited = set(range(len(U))) - visited
            while unvisited:
                unvisited_node = unvisited.pop()
                closest_visited = min(visited, key=lambda x: np.linalg.norm(np.array(U[x].position) - np.array(U[unvisited_node].position)))
                E.add((unvisited_node, closest_visited))
                E.add((closest_visited, unvisited_node))
                U[unvisited_node].neighbors.append(U[closest_visited])
                U[closest_visited].neighbors.append(U[unvisited_node])
                dfs(unvisited_node, visited)


        if group_size > 2:        
        # Ensure each agent has 2-3 neighbors
            for agent in U:
                if len(agent.neighbors) < 2:
                    # Add nearest non-neighbor as a neighbor
                    non_neighbors = [a for a in U if a not in agent.neighbors and a != agent]
                    nearest_non_neighbor = min(non_neighbors, key=lambda x: np.linalg.norm(np.array(agent.position) - np.array(x.position)))
                    agent.neighbors.append(nearest_non_neighbor)
                    nearest_non_neighbor.neighbors.append(agent)
                elif len(agent.neighbors) > 3:
                    # Remove furthest neighbor
                    furthest_neighbor = max(agent.neighbors, key=lambda x: np.linalg.norm(np.array(agent.position) - np.array(x.position)))
                    agent.neighbors.remove(furthest_neighbor)
                    furthest_neighbor.neighbors.remove(agent)

        # Remove duplicates from neighbor lists
        for vehicle in gp.group:
            vehicle.neighbors = list(set(vehicle.neighbors))
        
                # Print each agent's neighbors
        print("Agent Neighbors:")
        for i, agent in enumerate(U):
            neighbor_indices = [U.index(neighbor) for neighbor in agent.neighbors]
            print(f"Agent {agent.id}: Neighbors {neighbor_indices}")
        print()  # Add a blank line for readability
        
        # Plot the graph of vehicle relationships
        # self.plot_vehicle_graph(gp.group)     
        return gp
    
    
    def plot_vehicle_graph(self, group):
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Plot vehicles as nodes
        for vehicle in group:
            ax.plot(vehicle.x, vehicle.y, 'ro')
            ax.annotate(f'V{vehicle.id}', (vehicle.x, vehicle.y), xytext=(5, 5), textcoords='offset points')
        
        # Plot edges between neighbors
        for vehicle in group:
            for neighbor in vehicle.neighbors:
                ax.plot([vehicle.x, neighbor.x], [vehicle.y, neighbor.y], 'b-', alpha=0.5)
        
        ax.set_title('Vehicle Relationship Graph')
        ax.set_xlabel('X coordinate')
        ax.set_ylabel('Y coordinate')
        plt.grid(True)
        plt.show()
        

    ###############################################################################
    def velParallelSUSD(self,vehicles):
        """
        Calculate the parallel velocity component for SUSD algorithm in 2D.

        Parameters
        ----------
        vehicles : group
            The group object containing the current baseline and other vehicles.

        Returns
        -------
        numpy.ndarray
            2D parallel velocity vector
        """
        kp = 1  # Constant for parallel velocity calculation
        a0 = 200.0  # Desired inter-agent distance

        r_i = self.position[0:2]  # Current vehicle position
        q = vehicles.current_baseline

        v_para = np.zeros(2)  # Initialize parallel velocity component

        for neighbor in self.neighbors:
            r_j = neighbor.position[0:2]  # Neighbor position
            r_ij_dot_q = np.dot(r_j - r_i, q)
            a0_ij = a0 if r_ij_dot_q > 0 else -a0  # Asymmetric desired distance based on dot product
            v_para += kp * ((r_ij_dot_q - a0_ij) * q)

        return v_para
    #######################################################################

    def velPerpendicularSUSD(self, vehicles, pollution):
        """
        Calculate the perpendicular velocity component for SUSD algorithm in 2D.

        Parameters
        ----------
        pollution : Pollution
            The pollution object to get scalar field measurements.

        Returns
        -------
        numpy.ndarray
            2D perpendicular velocity vector along the SUSD direction
        """
        q = vehicles.current_baseline
        v_min = 50.0  # m/s
        v_max = 100.0  # m/s

        y_r_i = float(np.asarray(pollution.calculate_concentration(self.position)))  # Concentration for current vehicle
        

        # Calculate the unit vecotr n (n is perpendicular to q)
        n = np.array([-q[1], q[0]])
        n_unit = n / np.linalg.norm(n)

        # Calculate the perpendicular velocity magnitude.
        # Use adaptive normalization so tiny concentration differences spread
        # over a wider speed interval in each frame.
        concentrations = np.array(
            [float(np.asarray(pollution.calculate_concentration(agent.position))) for agent in vehicles.group],
            dtype=float,
        )
        conc_min = float(np.min(concentrations))
        conc_max = float(np.max(concentrations))
        conc_span = conc_max - conc_min

        if conc_span > 1e-12:
            y_normalized = np.clip((y_r_i - conc_min) / conc_span, 0.0, 1.0)
        else:
            y_min = 0.2e-5
            y_max = 2.5e-5
            y_normalized = np.clip((y_r_i - y_min) / (y_max - y_min), 0.0, 1.0)

        sensitivity = 14.0
        speed_weight = 1.0 / (1.0 + np.exp(sensitivity * (y_normalized - 0.5)))
        v_perp_mag = v_min + (v_max - v_min) * speed_weight
        
        # Calculate the projection of v_perp onto n
        v_perp_n = np.multiply(v_perp_mag, n_unit)

        return v_perp_n

class group:
    def __init__(self, group_size):
        self.group_size = group_size
        self.group = []
        self.velocity = []
        self.current_baseline = [-1,0]
        self.pca_tau = 1e-4
        self.pca_consensus_gain = 0.25
        self.baseline_gain = 0.2
        self.rotation_ccw_90 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)

    @staticmethod
    def _unit(vec, fallback=None):
        vec = np.array(vec, dtype=float)
        vec_norm = np.linalg.norm(vec)
        if vec_norm > 0:
            return vec / vec_norm

        if fallback is not None:
            fallback = np.array(fallback, dtype=float)
            fallback_norm = np.linalg.norm(fallback)
            if fallback_norm > 0:
                return fallback / fallback_norm

        return np.array([1.0, 0.0], dtype=float)

    def calculate_baseline(self):
        # PCA baseline update using Eq. (3) plus consensus for convergence.
        q_prev = self._unit(self.current_baseline)

        for agent in self.group:
            C_i, q_i, n_i, r_c_i = self.local_pca(agent, q_prev)
            agent.pca_covariance = C_i
            agent.pca_q = q_i
            agent.pca_n = n_i
            agent.pca_center = r_c_i

        # Local neighbor consensus: drives all agent PCA directions to align.
        consensused_q = {}
        for agent in self.group:
            q_ref = self._unit(agent.pca_q, fallback=q_prev)
            q_accum = q_ref.copy()
            count = 1

            for neighbor in agent.neighbors:
                q_neighbor = self._unit(neighbor.pca_q, fallback=q_ref)
                if np.dot(q_neighbor, q_ref) < 0:
                    q_neighbor = -q_neighbor
                q_accum += q_neighbor
                count += 1

            q_mean = self._unit(q_accum / count, fallback=q_ref)
            q_new = self._unit(
                (1.0 - self.pca_consensus_gain) * q_ref + self.pca_consensus_gain * q_mean,
                fallback=q_ref,
            )

            if np.dot(q_new, q_prev) < 0:
                q_new = -q_new
            consensused_q[agent] = q_new

        q_sum = np.zeros(2, dtype=float)
        for agent, q_new in consensused_q.items():
            agent.pca_q = q_new
            agent.pca_n = self.rotation_ccw_90 @ q_new
            q_sum += q_new

        q_target = self._unit(q_sum, fallback=q_prev)
        self.current_baseline = self._unit(
            (1.0 - self.baseline_gain) * q_prev + self.baseline_gain * q_target,
            fallback=q_prev,
        )

        self.update_neighbors()
        return self.current_baseline

    def local_pca(self, agent, q_reference):
        """
        Compute local covariance using only pairwise relative direction and
        relative distance between agents in H_i = N_i U {i}:

        relative_direction = (r1 - r2) / ||r1 - r2||
        relative_distance = ||r1 - r2||

        C_i is accumulated from (relative_distance^2) * (relative_direction relative_direction^T).

        d q_hat_i / d tau = (I - q_hat_i q_hat_i^T) C_i(t) q_hat_i
        n_hat_i = R q_hat_i
        """
        H_i = [agent] + list(agent.neighbors)
        C_i = np.zeros((2, 2), dtype=float)
        pair_count = 0

        for a in range(len(H_i)):
            r_a = np.array(H_i[a].position[:2], dtype=float)
            for b in range(a + 1, len(H_i)):
                r_b = np.array(H_i[b].position[:2], dtype=float)
                relative_vector = r_a - r_b
                relative_distance = np.linalg.norm(relative_vector)
                if relative_distance == 0:
                    continue

                relative_direction = relative_vector / relative_distance
                C_i += (relative_distance ** 2) * np.outer(relative_direction, relative_direction)
                pair_count += 1

        if pair_count > 0:
            C_i /= pair_count
        r_c_i = np.array(agent.position[:2], dtype=float)

        q_hat = self._unit(agent.pca_q, fallback=q_reference)
        projection = np.eye(2, dtype=float) - np.outer(q_hat, q_hat)
        dq_dtau = projection @ C_i @ q_hat

        # Discrete Oja update initialized from previous step q_i(t-dt).
        q_i = self._unit(q_hat + self.pca_tau * dq_dtau, fallback=q_hat)

        if np.dot(q_i, q_reference) < 0:
            q_i = -q_i

        n_i = self.rotation_ccw_90 @ q_i

        return C_i, q_i, n_i, r_c_i

    def update_neighbors(self):
        # Get the current baseline vector
        q = np.array(self.current_baseline)
        
        # Calculate projections of all agents onto q
        projections = []
        for i, agent in enumerate(self.group):
            r_i = np.array(agent.position[:2])
            r_parallel = np.dot(r_i, q) * q
            projections.append((i, r_parallel))
        
        # Sort agents based on their projections
        sorted_agents = sorted(projections, key=lambda x: np.linalg.norm(x[1]))
        
        # Update neighbors for each agent
        for i, agent in enumerate(self.group):
            agent_index = [x[0] for x in sorted_agents].index(i)
            
            # Initialize neighbors set
            agent.neighbors = set()
            
            # Add left neighbor if not leftmost
            if agent_index > 0:
                agent.neighbors.add(self.group[sorted_agents[agent_index - 1][0]])
            
            # Add right neighbor if not rightmost
            if agent_index < len(self.group) - 1:
                agent.neighbors.add(self.group[sorted_agents[agent_index + 1][0]])
