import numpy as np
import math
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION,OBS_STATE
from lerobot.casbot_inference.casbot_syn_infer import  CasbotSynInfer


def chunk_infer(dataset,casbot_infer,index,chunk_size=None,batchsize=1):
    if batchsize==1 and chunk_size is None:
        cur_data = dataset[index]
        obs_dict = {}
        for item in list(cur_data.keys()):
            if 'images' in item:
                np_data = cur_data[item].numpy() * 255
                np_data = np.transpose(np_data, (1, 2, 0))
                obs_dict[item.split('.')[-1]] =   np_data.astype(np.uint8) #np.repeat(img_Y_blur, 3, 2)
                #obs_dict[item.split('.')[-1]] = np.tile(np.expand_dims(np_data.astype(np.uint8), -1), (2))
            elif 'state' in item:
                for i, name in enumerate(casbot_infer.state_names):
                    obs_dict[name] = cur_data[item][i].numpy()
                    #obs_dict[name] = np.tile(np.expand_dims(obs_dict[name], -1), (2)).reshape(-1,2)
        action_predict = casbot_infer.infer_chunk(obs_dict)  #print(np.tile(np.expand_dims(obs_dict['LJ0'],-1),(2)).shape)
        action_tensor = action_predict.squeeze(0)
        action_tensor = action_tensor.to("cpu")
        return action_tensor,None
    else:
        batch_data_list = []
        action_data = []
        for batch_index in range(batchsize):
            data_index=batch_index*chunk_size + index
            if data_index < len(dataset):
                cur_data = dataset[data_index]
                obs_dict = {}
                for item in list(cur_data.keys()):
                    if 'images' in item:
                        np_data = cur_data[item].numpy() * 255
                        np_data = np.transpose(np_data, (1, 2, 0))
                        obs_dict[item.split('.')[-1]] = np_data.astype(np.uint8)
                    elif 'state' in item:
                        for i, name in enumerate(casbot_infer.state_names):
                            obs_dict[name] = cur_data[item][i].numpy()
                    elif 'action' in item:
                        for i in range(chunk_size):
                           cur_action_index = data_index+i
                           if cur_action_index<len(dataset):
                              action_data.append(dataset[cur_action_index]['action'])
                batch_data_list.append(casbot_infer.batch_data_chunk(obs_dict))
        dict_obs = {}
        batch_item_list =[]
        for item in batch_data_list[0]:
            if not isinstance(batch_data_list[0][item],torch.Tensor):
                dict_obs[item] = batch_data_list[0][item]
            else:
                dict_obs[item]=[]
                batch_item_list.append(item)
        for cur_obs in batch_data_list:
            for item in dict_obs:
                if isinstance(cur_obs[item],torch.Tensor):
                    dict_obs[item].append(cur_obs[item])
        for item_it in batch_item_list:
            dict_obs[item_it] = torch.concat(dict_obs[item_it])
        action_predict = casbot_infer.batch_infer_chunk(dict_obs)
        return action_predict.reshape(-1,action_data[0].shape[0])[0:len(action_data):],torch.stack(action_data,dim=0)

def eval_data_chunk(model_dir,data_dir,batchsize):
    repo_id = data_dir
    dataset = LeRobotDataset(repo_id, root=data_dir)
    casbot_infer = CasbotSynInfer(model_dir, state_name_=dataset.features[OBS_STATE]["names"], action_name_=dataset.features[ACTION]["names"])
    totle_num_episodes = dataset.num_episodes
    episode=0
    dataset = LeRobotDataset(repo_id, root=data_dir, episodes=[episode])
    action_predict_tensor,_ = chunk_infer(dataset, casbot_infer, index=0)
    chunk_size = action_predict_tensor.shape[0]
    dict_episode = {}
    for episode in range(totle_num_episodes):
        dataset = LeRobotDataset(repo_id, root=data_dir, episodes=[episode])
        episode_frames = dataset.hf_dataset.filter(lambda x: x["episode_index"] == episode)
        cur_episode = []
        for idx in range(0, len(episode_frames), chunk_size*batchsize):
            action_predict_tensor,action_true_tensor = chunk_infer(dataset, casbot_infer, index=idx,chunk_size=chunk_size,batchsize=batchsize)
            diff_action = torch.abs(action_predict_tensor - action_true_tensor).numpy()
            cur_episode.append(diff_action)
        np_episode = np.vstack(cur_episode)
        dict_episode[episode] = {'mean_error': np_episode.mean(axis=0), 'max_error': np_episode.max(axis=0)}
    mean_error = []
    max_error = []
    for item in dict_episode:
        mean_error.append(dict_episode[item]['mean_error'])
        max_error.append(dict_episode[item]['max_error'])
    mean_error = np.array(mean_error)
    mean_error = mean_error.mean(axis=0)
    max_error = np.array(max_error)
    max_error = max_error.max(axis=0)
    return mean_error, max_error
def eval_data(model_dir,data_dir):
    repo_id = data_dir
    dataset = LeRobotDataset(repo_id, root=data_dir)
    casbot_infer = CasbotSynInfer(model_dir, state_name_=dataset.features[OBS_STATE]["names"],action_name_=dataset.features[ACTION]["names"])
    totle_num_episodes = dataset.num_episodes
    dict_episode ={}
    for episode in range(totle_num_episodes):
        dataset = LeRobotDataset(repo_id, root=data_dir, episodes=[episode])
        episode_frames = dataset.hf_dataset.filter(lambda x: x["episode_index"] ==episode)
        cur_episode = []
        for idx in range(len(episode_frames)):
            cur_data = dataset[idx]
            obs_dict = {}
            action = {}
            for item in list(cur_data.keys()):
                if 'images' in item :
                    np_data=cur_data[item].numpy()*255
                    np_data =  np.transpose(np_data,(1,2,0))
                    obs_dict[item.split('.')[-1]] = np_data.astype(np.uint8)
                elif 'state' in item:
                    for i, name in enumerate(casbot_infer.state_names):
                        obs_dict[name] = cur_data[item][i].numpy()
                elif 'action' in item:
                    for i, name in enumerate(casbot_infer.action_names):
                        obs_dict[name] = cur_data[item][i].numpy()
                        action[name] = float(obs_dict[name])
            action_predict = casbot_infer.infer(obs_dict)
            cur_action_lst = []
            for item in action_predict:
                diff = math.fabs(action_predict[item] - action[item])
                cur_action_lst.append(diff)
            cur_episode.append(cur_action_lst)
        np_episode = np.array(cur_episode)
        dict_episode[episode] = {'mean_error':np_episode.mean(axis=0),'max_error':np_episode.max(axis=0)}
    mean_error=[]
    max_error=[]
    for item in dict_episode:
        mean_error.append(dict_episode[item]['mean_error'])
        max_error.append(dict_episode[item]['max_error'])
    mean_error = np.array(mean_error)
    mean_error = mean_error.mean(axis=0)

    max_error = np.array(max_error)
    max_error = max_error.max(axis=0)
    return mean_error,max_error
if __name__ == "__main__":
    data_dir= ''
    model_dir = ''
    mean_error,max_error = eval_data(model_dir, data_dir)
    print(mean_error,max_error)


