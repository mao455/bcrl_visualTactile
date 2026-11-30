"""Exact InferencerV3.action_aggregate extraction; no communication dependencies."""
import torch
import numpy as np


def tensor_to_list(x):
    return x.detach().cpu().tolist()


class InferencerV3:
    def action_aggregate(self, result_dict):
            def calcualte_fk_pos(action_ja, forward_jimap_dict, robot_chain, target_link):
                N = action_ja.shape[0]
                link_poses_urdf = robot_chain[target_link].forward_kinematics(action_ja[:, forward_jimap_dict[target_link]])
                link_mats_urdf = link_poses_urdf.get_matrix().reshape(N, 4, 4)
                pos = link_mats_urdf[..., :3, 3]
                return pos
    
            output_dict = dict()
    
            for idx, action_n in enumerate(self.action_output):
                if "rel" in action_n:
                    assert self.agg_cfg is None or (not self.agg_cfg[action_n]["agg_flag"]), "rel action does not support agg_cfg"
    
                action_v = result_dict[action_n].squeeze(0)
                if self.agg_cfg is None or (not self.agg_cfg[action_n]["agg_flag"]):
                    output_action = action_v
                    with_raw = True if self.agg_cfg is None else self.agg_cfg[action_n]["with_raw"]
                    output_chunk = 40 if self.agg_cfg is None else self.agg_cfg[action_n]["output_chunk"]
                else:
                    agg_num = self.agg_cfg[action_n]["agg_num"]
                    action_list = self.agg_cfg[action_n]["action_list"]
                    hz_multiple = self.agg_cfg[action_n]["hz_multiple"]
                    output_chunk = self.agg_cfg[action_n]["output_chunk"]
                    with_raw = self.agg_cfg[action_n]["with_raw"]
    
                    action_dim = action_v.shape[-1]
                    num_queries = action_v.shape[0]
    
                    action_list.append(action_v.detach().clone())
                    pad_num = agg_num - len(action_list)
    
                    if pad_num > 0:
                        pad_action = action_list[0]
                        action_list = [pad_action for _ in range(pad_num)] + action_list
    
                    while len(action_list) > agg_num:
                        action_list.pop(0)
    
                    # aggregation
                    action_tensor = torch.zeros((agg_num, agg_num * hz_multiple + num_queries, action_dim)).to(action_v.device)
                    for i in range(agg_num):
                        action_tensor[i, i * hz_multiple: (i * hz_multiple + num_queries), :] = action_list[i]
    
                    exp_weights_matrix = self.exp_weights_matrix_dict[action_n]
                    action_tensor = action_tensor[:, (agg_num - 1) * hz_multiple : (agg_num - 1) * hz_multiple + output_chunk] # [agg_num, output_chunk, action_dim]
                    current_exp_weights = (
                        exp_weights_matrix[min(len(action_list), agg_num) - 1]
                        .unsqueeze(-1)
                        .expand(-1, -1, action_dim)
                        .to(action_v.device)
                    )
                    output_action = (action_tensor * current_exp_weights).sum(dim=0)
                    assert output_action.shape == (output_chunk, action_dim), f"Expected output_action shape {(output_chunk, action_dim)}, but got {output_action.shape}"
    
                offset = 0 if self.agg_cfg is None else self.agg_cfg[action_n]["offset"]
    
                if self.inference_type == "v2":
                    out_action = output_action[offset:,:].to(torch.float32)
                    raw_action = action_v[offset:offset+output_chunk].to(torch.float32)
                    output_dict[action_n] = tensor_to_list(out_action)
                    if with_raw:
                        output_dict[f"{action_n}/raw"] = tensor_to_list(raw_action)
    
                    with_fk = self.agg_cfg[action_n]["with_fk"]
                    if with_fk is not None:
                        target_links = with_fk["target_links"]
                        robot_chain = with_fk["robot_chain"]
                        forward_jimap_dict = with_fk["forward_jimap_dict"]
    
                        for target_link in target_links:
                            if robot_chain[target_link].device != out_action.device:
                                robot_chain[target_link] = robot_chain[target_link].to(
                                    dtype=out_action.dtype, device=out_action.device
                                )
                            out_pos = calcualte_fk_pos(out_action, forward_jimap_dict, robot_chain, target_link)
                            output_dict[f"{action_n}/{target_link}"] = tensor_to_list(out_pos)
                            if with_raw:
                                raw_pos = calcualte_fk_pos(raw_action, forward_jimap_dict, robot_chain, target_link)
                                output_dict[f"{action_n}/raw/{target_link}"] = tensor_to_list(raw_pos)
                else:
                    raise NotImplementedError
    
            if self.obs_timestamp_key is not None:
                obs_input_timestamp = self.env.obs[self.obs_timestamp_key][-1]
                print(f"[obs_timestamp] obs {obs_input_timestamp:0.3f} at {time.time():0.6f}")
                output_dict['obs_timestamp'] = obs_input_timestamp
                output_dict['action_execute_ts'] = obs_input_timestamp + self.action_execute_dt
    
            return output_dict


def make_aggregator(dim=29, horizon=100, stride=6):
    obj=InferencerV3()
    obj.action_output=['action'];obj.inference_type='v2';obj.obs_timestamp_key=None
    agg_num=len(range(0,horizon,stride));output_chunk=stride
    obj.agg_cfg={'action':dict(agg_flag=True,agg_num=agg_num,action_list=[],
        hz_multiple=stride,output_chunk=output_chunk,with_raw=True,with_fk=None,offset=0)}
    # Exact matrix construction from author InferencerV3.__init__.
    matrix=np.zeros((agg_num,agg_num,output_chunk))
    flag=np.zeros((agg_num,agg_num*stride+horizon))
    for i in range(agg_num):
        current=np.zeros((agg_num,output_chunk))
        flag[-i-1,(agg_num-1-i)*stride:(agg_num-1-i)*stride+horizon]=1
        for j in range((agg_num-1)*stride,(agg_num-1)*stride+output_chunk):
            weights=np.exp(-.01*np.arange(sum(flag[:,j]!=0)))
            current[-len(weights):,j-(agg_num-1)*stride]=weights[::-1]/weights.sum()
        matrix[i]=current
    obj.exp_weights_matrix_dict={'action':torch.from_numpy(matrix)}
    return obj
