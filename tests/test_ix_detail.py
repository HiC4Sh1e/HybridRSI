import tempfile
import unittest
from pathlib import Path
import numpy as np
from hybridrsi.ix_detail import intervals, fence_graph

class IxTests(unittest.TestCase):
    def test_modes(self):
        row=[0]*1368
        for i,j in enumerate((2,2,20)):
            row[888+i*12:900+i*12]=[1,2,3,4,5,5+j,6+j,7+j,8+j,1,32768,1]
        rows=intervals([[row,row]],{'2':[1,1],'1':[0,0],'0':[0,0]})
        self.assertEqual(rows[0]['matched_peers'],1)
        self.assertNotIn('select_ratio',rows[2])
        row[890]=1
        with self.assertRaises(ValueError):intervals([[row,row]],{})

    def test_epochs(self):
        log=np.zeros((8,3,4),dtype=np.int64)
        log[:,:,0]=[4,5,6]
        log[:,:,1]=np.arange(8)[:,None]*1000+[1,11,21]
        log[:,:,2]=log[:,:,1]
        bounds=[[3]*8,[6]*8]
        with tempfile.TemporaryDirectory() as d:
            r=fence_graph(log,bounds,Path(d))
            self.assertEqual(r['dependencies'],192)
            self.assertEqual(r['joint_ticks'],2)
            self.assertEqual(sum(r['solo_ticks']),0)
            log[3,2,0]=5
            with self.assertRaises(ValueError):fence_graph(log,bounds,Path(d))

    def test_dual_pass(self):
        from hybridrsi.ix_detail import arithmetic
        p=dict(hotspots=[dict(device=str(i),name='fp4_chain',calls=1,bytes=10,value=2) for i in range(8)])
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'pmu.csv'
            data='Device_id,Name,aic_cube_fops,aiv_vector_fops\n'+''.join(f'{i},fp4_chain,100,20\n' for i in reversed(range(8)))
            f.write_text(data)
            self.assertEqual(arithmetic(f,p)['ranks']['7']['cube_ops_per_byte'],10)
            for bad in (data+'0,fp4_chain,100,20\n',data.replace('100','nan'),data.replace('7,fp4_chain','8,fp4_chain')):
                f.write_text(bad)
                with self.assertRaises(ValueError):arithmetic(f,p)
