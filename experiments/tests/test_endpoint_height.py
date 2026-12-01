import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/deployment'))
from robots.robocasa.blocking_robot_env import ObstacleReachBlockingRoboCasaEnv
from experiments.runner import parser,ladder,commands

class EndpointHeightTest(unittest.TestCase):
    def sample(self,below):
        wrapper=object.__new__(ObstacleReachBlockingRoboCasaEnv)
        env=SimpleNamespace(_get_base_world_pose=lambda:(np.zeros(3),np.eye(3)),
            _reach_home_eef_pos=np.array([.4,0,1.25]),_reach_min_distance=.2,_reach_max_distance=.35)
        for k,v in dict(_env=env,_obstacle_clearance_m=.03,_obstacle_lateral_jitter_std=0.,_obstacle_endpoint_below_top_m=below,_obstacle_direction='random').items():
            object.__setattr__(wrapper,k,v)
        meta=dict(world_pos=[.4,0,1.103],world_top_z=1.283,y_half_extent_m=.135,name='test')
        return np.array(wrapper._sample_obstacle_reach_targets(0,meta))
    def test_only_endpoint_height_changes_and_obstacle_still_between(self):
        old=self.sample(None); new=self.sample(.05)
        np.testing.assert_array_equal(old[:,:2],new[:,:2])
        np.testing.assert_allclose(old[:,2],1.103)
        np.testing.assert_allclose(new[:,2],1.233)
        self.assertLess(new[0,1]*new[1,1],0)
        self.assertAlmostEqual(np.linalg.norm(new[0]-new[1]),.33)
    def test_option_recorded_and_forwarded(self):
        c=ladder(parser().parse_args(['run', "--preset", "legacy",'--output','/tmp/height-check','--obstacle-endpoint-below-top','.05']))[0]
        server,_=commands(c,Path('/tmp/trial'))
        self.assertEqual(server[server.index('--obstacle-endpoint-below-top')+1],'0.05')
    def test_bad_values_rejected(self):
        for value in ['0','-1','nan','inf']:
            with self.assertRaises(ValueError):
                ladder(parser().parse_args(['run', "--preset", "legacy",'--output','/tmp/height-check','--obstacle-endpoint-below-top',value]))
if __name__=='__main__':unittest.main()
