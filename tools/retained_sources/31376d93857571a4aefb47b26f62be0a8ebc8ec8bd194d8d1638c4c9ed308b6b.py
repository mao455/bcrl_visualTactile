"""Prepare reviewed source changes; installation waits for graph owners to close."""
from pathlib import Path
import hashlib,json,difflib
BASE=Path('outputs/visuotactile/run/ab_next_stage_20261203_01/staging')
changes={}
def replace(path,old,new):
    initial,current=changes.get(path,(Path(path).read_text(),Path(path).read_text()))
    assert current.count(old)==1,(path,old[:80],current.count(old))
    changes[path]=(initial,current.replace(old,new))
replace('tools/tight_fresh_train.py',
"    return data_root,data,records,torch.load(data_root/'statistics.pt',weights_only=False,map_location='cpu')",
"""    from visuotactile.frontend_sensor import load as load_front_sensor,attach as attach_front_sensor
    attach_front_sensor(records,data,load_front_sensor(root))
    return data_root,data,records,torch.load(data_root/'statistics.pt',weights_only=False,map_location='cpu')""")
replace('tools/tight_fresh_train.py',
"    pose_contexts=pose_reports=None;pose_exposure=empty_exposure() if auxiliary else None",
"""    from visuotactile.frontend_sensor import load as load_front_sensor,install as install_front_sensor
    front_sensor=load_front_sensor(root)
    if front_sensor is not None and auxiliary is not None:raise ValueError('Separate geometry-input and auxiliary-loss experiments')
    pose_contexts=pose_reports=None;pose_exposure=empty_exposure() if auxiliary else None""")
replace('tools/tight_fresh_train.py',
"            source=torch.load(path,map_location='cpu',weights_only=False)\n            if transdex is not None:",
"""            source=torch.load(path,map_location='cpu',weights_only=False)
            if source.get('configuration',{}).get('frontend_sensor_geometry') is not None:
                raise ValueError('This experiment initializes a new geometry branch from the registered nongeometry parent')
            if transdex is not None:""")
replace('tools/tight_fresh_train.py',
"        averaged=copy.deepcopy(model).eval().requires_grad_(False);ema=EMAModel(averaged,power=.75)",
"""        if front_sensor is not None:
            install_front_sensor(model,front_sensor)
            atomic_json(out/'frontend_sensor_initialization.json',dict(profile=front_sensor,
                zero_initial_delta=bool(model.frontend_geometry.net[-1].weight.count_nonzero()==0 and model.frontend_geometry.net[-1].bias.count_nonzero()==0),
                original_parameters_loaded_before_install=True,teacher_used=False))
        averaged=copy.deepcopy(model).eval().requires_grad_(False);ema=EMAModel(averaged,power=.75)""")
replace('tools/tight_fresh_train.py',
"    if recurrent_execution is not None:config['recurrent_execution']=recurrent_execution",
"""    if front_sensor is not None:config['frontend_sensor_geometry']=front_sensor
    if recurrent_execution is not None:config['recurrent_execution']=recurrent_execution""")
replace('visuotactile/models/native_dp.py',
"    model.load_state_dict(payload['ema'] if ema else payload['model'])",
"""    sensor=payload.get('configuration',{}).get('frontend_sensor_geometry')
    if sensor is not None:
        if payload.get('updates',0)<1:raise ValueError('Geometry-conditioned frontend requires actual training')
        from ..frontend_sensor import install
        install(model,sensor)
    model.load_state_dict(payload['ema'] if ema else payload['model'])""")
replace('visuotactile/models/native_dp.py',
"                conditions.append(model.condition(memory, stamp))",
"""                from ..frontend_sensor import fuse
                geometry=record.get('sensor_geometry')
                conditions.append(fuse(model,model.condition(memory, stamp),
                    None if geometry is None else geometry[tick:tick+1]))""")
replace('visuotactile/continuous_vision.py',
"    if return_visual:\n        ticks=torch.arange(start,stop,device=device)",
"""    if hasattr(model,'frontend_geometry'):
        from .frontend_sensor import fuse
        condition=fuse(model,condition,record['sensor_geometry'].to(device)[anchors])
    if return_visual:
        ticks=torch.arange(start,stop,device=device)""")
replace('visuotactile/trajectory_batch.py',
"        results.append((condition, anchors))",
"""        if hasattr(model,'frontend_geometry'):
            from .frontend_sensor import fuse
            condition=fuse(model,condition,records[lane]['sensor_geometry'].to(device)[anchors])
        results.append((condition, anchors))""")
replace('visuotactile/native_data.py',
"            if tick%stride==0:\n                if conditions is not None:",
"""            if tick%stride==0:
                from .frontend_sensor import fuse
                geometry=record.get('sensor_geometry')
                condition=fuse(base,base.condition(memory,stamp),None if geometry is None else geometry[tick:tick+1])
                if conditions is not None:""")
replace('visuotactile/native_data.py',"conditions.append(base.condition(memory,stamp))","conditions.append(condition)")
replace('visuotactile/native_data.py',"plan=base.predict(base.condition(memory,stamp),generator,**sampling)","plan=base.predict(condition,generator,**sampling)")
replace('tools/tight_finish.py',
"                    with lease.block():model=load_policy(saved,'cuda:0').requires_grad_(False).eval()\n                    del saved",
"""                    with lease.block():model=load_policy(saved,'cuda:0').requires_grad_(False).eval()
                    if hasattr(model,'frontend_geometry'):
                        from visuotactile.frontend_sensor import attach
                        attach(records,data,model.frontend_geometry_profile)
                    del saved""")
replace('visuotactile/native_controller.py',
"        self.device, self.dino = torch.device(device), dino\n        self.first_plan_recorder = first_plan_recorder",
"""        self.device, self.dino = torch.device(device), dino
        if hasattr(self.model,'frontend_geometry'):
            from .sensor_feedback import OnlineGeometry
            self.frontend_sensor=OnlineGeometry(self.model.frontend_geometry_profile['sensor'],metadata)
        self.first_plan_recorder = first_plan_recorder""")
replace('visuotactile/native_controller.py',
"        if step % self.planning_stride == 0:\n            self.last_condition = self.model.condition(self.memory, stamp.to(self.device))",
"""        estimated=None
        if hasattr(self,'frontend_sensor'):
            sensor_timer=self.timings.begin('frontend_sensor_geometry',step)
            estimated=torch.from_numpy(self.frontend_sensor.packet(packet))[None]
            self.timings.finish(sensor_timer)
        if step % self.planning_stride == 0:
            from .frontend_sensor import fuse
            self.last_condition = fuse(self.model,self.model.condition(self.memory, stamp.to(self.device)),estimated)""")
replace('visuotactile/batched_controller.py',
"            controller.base.dino = CurrentFrame()\n            if saved['configuration'].get('sensor_geometry') is not None:",
"""            controller.base.dino = CurrentFrame()
            if hasattr(controller.model,'frontend_geometry'):
                from .sensor_feedback import OnlineGeometry
                controller.base.frontend_sensor=OnlineGeometry(controller.model.frontend_geometry_profile['sensor'],metadata,lane)
            if saved['configuration'].get('sensor_geometry') is not None:""")
replace('visuotactile/gpu_batch_controller.py',
"        replanners=[i for i,tick in enumerate(clocks) if tick%self.planning_stride==0]",
"""        estimated_front=None
        if hasattr(model,'frontend_geometry'):
            observed=[]
            for lane,b,tick in zip(ids,bases,clocks):
                measured_front=b.timings.begin('frontend_sensor_geometry',tick)
                observed.append(torch.from_numpy(b.frontend_sensor.packet(packet,lane)))
                b.timings.finish(measured_front)
            estimated_front=torch.stack(observed).to(device)
        replanners=[i for i,tick in enumerate(clocks) if tick%self.planning_stride==0]""")
replace('visuotactile/gpu_batch_controller.py',
"            prediction=model.predict(condition,[bases[i].generator for i in replanners],scheduler_index_mode='host')",
"""            if estimated_front is not None:
                from .frontend_sensor import fuse
                condition=fuse(model,condition,estimated_front[replanners])
            prediction=model.predict(condition,[bases[i].generator for i in replanners],scheduler_index_mode='host')""")
out=BASE/'frontend_patch_sources';out.mkdir(exist_ok=False)
patch=[]
for name,(before,after) in changes.items():
    dest=out/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(after)
    patch.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='a/'+name,tofile='b/'+name))
(BASE/'frontend_sensor.patch').write_text(''.join(patch))
(BASE/'frontend_source_bindings.json').write_text(json.dumps({name:hashlib.sha256(before.encode()).hexdigest() for name,(before,_) in changes.items()},indent=2))
print('prepared',len(changes),'source files')
