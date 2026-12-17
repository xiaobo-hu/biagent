from lerobot.utils.constants import ACTION,OBS_STATE
from lerobot.policies.pretrained import PreTrainedConfig
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.policies.factory import make_pre_post_processors,casbot_make_policy
import torch
class CasbotSynInfer:
    def __init__(self,model_dir,n_action_steps=None,state_name_=None,action_name_=None):
        if isinstance(state_name_[0], list):
             state_name_ =state_name_[0]
        if isinstance(action_name_[0], list):
             action_name_ =action_name_[0]

        config = PreTrainedConfig.from_pretrained(pretrained_name_or_path=model_dir)
        if not (n_action_steps is None):
           config.n_action_steps = n_action_steps
        config.pretrained_path = model_dir
        self.casbot_metadata={}
        for cur_item in config.input_features:
            cur_image_shape = config.input_features[cur_item].shape
            if 'image' in cur_item:
                if cur_image_shape[0]==3:
                   new_shape = (cur_image_shape[1],cur_image_shape[2],cur_image_shape[0])
                else:
                    new_shape = cur_image_shape
                self.casbot_metadata[cur_item] = {'dtype': 'video','shape': new_shape,'names': ['height', 'width', 'channels']}
            else:
                if state_name_ is None:
                   state_name =[str(i) for i in range(cur_image_shape[0])]
                else:
                   state_name = state_name_
                self.casbot_metadata[cur_item] = {'dtype': 'float32', 'shape': config.input_features[cur_item].shape,'names': state_name}
        if action_name_ is None:
            action_name_ = [str(i) for i in range(config.output_features['action'].shape[0])]
            self.casbot_metadata['action'] = {'dtype': 'float32', 'shape': config.output_features['action'].shape, 'names': action_name_}
        else:
           self.casbot_metadata['action'] = {'dtype': 'float32','shape': (len(action_name_),),'names':action_name_}
        self.model = casbot_make_policy(config,self.casbot_metadata)
        self.model.reset()
        self.preprocess, self.postprocess = make_pre_post_processors(policy_cfg=config,pretrained_path=model_dir)

        self.state_names = self.casbot_metadata[OBS_STATE]['names']
        self.action_names = self.casbot_metadata[ACTION]['names']
    def infer(self,obs_dict):
        obs_frame = build_inference_frame(observation=obs_dict, ds_features=self.casbot_metadata, device='cuda')
        obs = self.preprocess(obs_frame)
        action_predict =self.model.select_action(obs)
        action_predict = self.postprocess(action_predict)
        action_predict = make_robot_action(action_predict, self.casbot_metadata)
        return action_predict
    def infer_chunk(self,obs_dict):
        obs_frame = build_inference_frame(observation=obs_dict, ds_features=self.casbot_metadata, device='cuda')
        obs = self.preprocess(obs_frame)
        action_predict = self.model.predict_action_chunk(obs)
        action_predict = self.postprocess(action_predict)
        #action_predict = make_robot_action(action_predict, self.casbot_metadata)
        return action_predict
    def batch_infer_chunk(self,obs_frame):
        obs = self.preprocess(obs_frame)
        action_predict = self.model.predict_action_chunk(obs)
        action_predict = self.postprocess(action_predict)
        # action_predict = make_robot_action(action_predict, self.casbot_metadata)
        return action_predict
    def batch_data_chunk(self,obs_dict):
        obs_frame = build_inference_frame(observation=obs_dict, ds_features=self.casbot_metadata, device='cuda')
        return obs_frame
if __name__ =="__main__":
    pass


