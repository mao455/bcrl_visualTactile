"""Prepare reviewed integration in staging; apply only with no active source users."""
import json
from pathlib import Path
from visuotactile.compact import sha256
ROOT=Path('outputs/visuotactile/run/ab_next_stage_20261203_01/staging')
CHANGES=[]
def change(path, old, new, count=1):
    CHANGES.append(dict(path=path,old=old,new=new,count=count))

change('visuotactile/models/native_dp.py',
"        queries, summaries, histories, history_masks = [], [], [], []\n",
"        geometry = self.sensor_geometry(inputs['sensor_geometry']) if hasattr(self,'sensor_geometry') else None\n        if geometry is not None and geometry.shape != (batch,steps,self.width):\n            raise ValueError('Sensor geometry and robot tick shapes differ')\n        queries, summaries, histories, history_masks = [], [], [], []\n")
change('visuotactile/models/native_dp.py',
"            memory_state = torch.where(active, self.memory(feedback, memory_state), memory_state)\n",
"            if geometry is not None:feedback = feedback + geometry[:, tick]\n            memory_state = torch.where(active, self.memory(feedback, memory_state), memory_state)\n")
change('visuotactile/models/native_dp.py',
"    model.load_state_dict(state)\n    return model.eval()\n",
"    if configuration.get('sensor_geometry') is not None:\n        from ..sensor_feedback import install\n        audit=configuration.get('sensor_geometry_initialization',{})\n        if payload.get('updates',0)<1 or audit.get('requires_training_before_deployment') is not True:\n            raise ValueError('Sensor-conditioned backend requires new training and initialization receipt')\n        model=install(model,configuration['sensor_geometry'])\n    model.load_state_dict(state)\n    return model.eval()\n")
change('visuotactile/native_data.py',
"    inputs={k:tensor([padded(r[k],start,stop) for r in records]) for k in keys}\n",
"    if any('sensor_geometry' in r for r in records):\n        if not all('sensor_geometry' in r for r in records):raise ValueError('Incomplete sensor geometry batch')\n        keys+=('sensor_geometry',)\n    inputs={k:tensor([padded(r[k],start,stop) for r in records]) for k in keys}\n")
change('visuotactile/anchor_continue.py',
"    if tick_window is not None:\n        configuration['history']='current-weight full prefix only after optimizer update; unchanged-weight detached carry between32tick chunks'\n",
"    if v.get('sensor_geometry') is not None:\n        from .sensor_feedback import install,attach_records\n        if not v.get('continuation_from'):raise ValueError('Sensor variant requires a complete trained A/B source')\n        model=install(model,v['sensor_geometry'])\n        configuration['sensor_geometry_cache_audit']=attach_records(records,data,v['sensor_geometry'])\n        configuration['sensor_geometry_initialization']=dict(old_parameters_and_buffers_preserved=True,\n            new_parameters='sensor_geometry.net only; final layer zero',requires_training_before_deployment=True)\n        configuration['architecture']=model.architecture()\n        configuration['architecture']['sensor_geometry']=v['sensor_geometry']\n    if tick_window is not None:\n        configuration['history']='current-weight full prefix only after optimizer update; unchanged-weight detached carry between32tick chunks'\n")
change('visuotactile/native_controller.py',
"        self.residual_scales_cpu=self.residual.scales.detach().cpu()\n",
"        self.residual_scales_cpu=self.residual.scales.detach().cpu()\n        if config.get('sensor_geometry') is not None:\n            from .sensor_feedback import OnlineGeometry\n            self.sensor_geometry=OnlineGeometry(config['sensor_geometry'],metadata)\n")
change('visuotactile/native_controller.py',
"        inputs=residual_batch([record],0,1,self.device)\n",
"        if hasattr(self,'sensor_geometry'):\n            sensor_time=self.timings.begin('sensor_geometry',tick)\n            record['sensor_geometry']=torch.from_numpy(self.sensor_geometry.packet(packet))[None]\n            self.timings.finish(sensor_time)\n        inputs=residual_batch([record],0,1,self.device)\n")
change('visuotactile/native_controller.py',
"        if hasattr(self,'batch_observed_counts'):result['batch_observed_counts']=dict(self.batch_observed_counts)\n",
"        if hasattr(self,'batch_observed_counts'):result['batch_observed_counts']=dict(self.batch_observed_counts)\n        if hasattr(self,'sensor_geometry'):\n            result['sensor_geometry']=dict(profile=self.sensor_geometry.config,calibration=self.sensor_geometry.calibration,\n                rows=self.sensor_geometry.records,scope='Actual RGB-D/FK estimates used by the learned student; no truth or expert input')\n")
change('visuotactile/batched_controller.py',
"            controller.base.dino = CurrentFrame()\n",
"            controller.base.dino = CurrentFrame()\n            if saved['configuration'].get('sensor_geometry') is not None:\n                from .sensor_feedback import OnlineGeometry\n                controller.sensor_geometry=OnlineGeometry(saved['configuration']['sensor_geometry'],metadata,lane)\n")
change('visuotactile/gpu_batch_controller.py',
"        raw, next_state=rear(inputs,stack_lane_trees([c.state for c in controllers]))\n",
"        if hasattr(rear,'sensor_geometry'):\n            observed=[]\n            for c,lane,tick in zip(controllers,ids,clocks):\n                sensor_time=c.timings.begin('sensor_geometry',tick)\n                observed.append(torch.from_numpy(c.sensor_geometry.packet(packet,lane)))\n                c.timings.finish(sensor_time)\n            inputs['sensor_geometry']=torch.stack(observed).to(device)[:,None]\n        raw, next_state=rear(inputs,stack_lane_trees([c.state for c in controllers]))\n")

if __name__=='__main__':
    files={c['path'] for c in CHANGES};receipts=[]
    for filename in sorted(files):
        value=Path(filename).read_text()
        for c in [c for c in CHANGES if c['path']==filename]:
            assert value.count(c['old'])==c['count'],(filename,value.count(c['old']))
            value=value.replace(c['old'],c['new'])
        compile(value,filename,'exec')
        out=ROOT/'integration'/filename;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(value)
        receipts.append(dict(path=filename,original_sha256=sha256(filename),staged_sha256=sha256(out)))
    (ROOT/'sensor_integration_receipts.json').write_text(json.dumps(receipts,indent=2))
    print(json.dumps(receipts,indent=2))
