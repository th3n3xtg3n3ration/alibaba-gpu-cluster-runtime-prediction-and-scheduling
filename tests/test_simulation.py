"""
tests/test_simulation.py

Unit tests for src.simulation.

Verifies the multi-node discrete-event simulator using deterministic workloads.
"""
import unittest
import pandas as pd
from src.simulation import (
    FIFOScheduler,
    Machine,
    MultiNodeClusterSimulator,
    provision_heterogeneous_gpu_cluster,
)

class TestSimulation(unittest.TestCase):
    def test_multinode_simulator_uses_additional_machine(self):
        """Multi-node simulator should place concurrent jobs on separate machines when possible."""
        jobs = pd.DataFrame({
            "job_id": [1, 2],
            "submit_time": [0.0, 0.0],
            "runtime": [10.0, 10.0],
            "num_cpu": [2.0, 2.0],
            "num_gpu": [1.0, 1.0],
        })
        machines = [
            Machine(machine_id=0, cpu_capacity=8.0, gpu_capacity=1.0),
            Machine(machine_id=1, cpu_capacity=8.0, gpu_capacity=1.0),
        ]

        sim = MultiNodeClusterSimulator(FIFOScheduler(), machines)
        res = sim.run(jobs).sort_values("job_id").reset_index(drop=True)

        self.assertEqual(res["start_time"].tolist(), [0.0, 0.0])
        self.assertEqual(sorted(res["machine_id"].tolist()), [0, 1])

    def test_provision_heterogeneous_gpu_cluster_counts(self):
        """Provisioned heterogeneous cluster should return the requested machine mix."""
        machines = provision_heterogeneous_gpu_cluster(n_high=2, n_mid=3, n_cpu=1)

        self.assertEqual(len(machines), 6)
        self.assertEqual([m.gpu_capacity for m in machines[:2]], [8.0, 8.0])
        self.assertEqual([m.gpu_capacity for m in machines[2:5]], [2.0, 2.0, 2.0])
        self.assertEqual(machines[5].gpu_capacity, 0.0)

if __name__ == "__main__":
    unittest.main()
