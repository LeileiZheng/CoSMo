import os.path as op
import torch.utils.data as data

from utils.util import *

class PWData(data.Dataset):
    def __init__(self,
                 data_path,
                 stage,
                 api_cate=None,
                 mashup_cate=None):
        self.__dict__.update(locals())
        self.check_files()

    def __len__(self):
        return len(self.session_data)

    def __getitem__(self, i):
        temp = self.session_data[i]
        sample = {
            'mashup_name': temp[0],
            'mashup_desc': temp[1]['mashup_desc'],
            'mashup_cate': temp[1]['mashup_cate'],
            'api_name': temp[1]['api_name'],
            # 'api_desc': temp[1]['api_desc'],
            # 'apis_id': temp[1]['apis']['id'],
            'api_cate': temp[1]['api_cate'],
            'api_cate_id': temp[1]['api_cate_id'],
            'mashup_cate_id': temp[1]['mashup_cate_id'],
        }
        return sample

    def check_files(self):
        if self.stage=='train':
            filename="train_data.json"
        elif self.stage=='valid':
            filename="valid_data.json"
        elif self.stage=='test':
            filename="test_data.json" # test_data.json"
        data_path=op.join(self.data_path, filename)
        self.session_data = self.session_data4frame(data_path)

    def session_data4frame(self, datapath):
        tvt_data = get_json_data(datapath)

        for k, v in tvt_data.items():
            api_cate_id = []
            v['mashup_cate'] = [i.lower() for i in v['mashup_cate']]
            v['api_cate'] = [[i.lower() for i in sub] for sub in v['api_cate']]

            mashup_cate_id = [self.mashup_cate[i] for i in v['mashup_cate']]
            for api_cate in v['api_cate']:
                api_cate_id.append([self.api_cate[i] for i in api_cate])
            tvt_data[k]['api_cate_id'] = api_cate_id
            tvt_data[k]['mashup_cate_id'] = mashup_cate_id
        if self.stage == 'test' or self.stage == 'valid':
            return list(tvt_data.items())
        #
        single_data = []
        for k, v in tvt_data.items(): # 针对每个mashup
            for api_index in range(len(v['api_name'])): # 针对每个mashup=>包含的每个api
                single_data.append((k, {'mashup_desc': v['mashup_desc'],
                                        'mashup_cate': v['mashup_cate'],
                                        'mashup_cate_id': v['mashup_cate_id'],
                                        'api_name': v['api_name'][api_index],
                                        # 'api_desc': v['api_desc'][api_index],
                                        'api_cate': v['api_cate'][api_index],
                                        'api_cate_id': v['api_cate_id'][api_index], # [cate_data[i] for i in v['api_cate'][index]],
                                        }))
        print(f'the number of {self.stage} data: {len(single_data)}')
        return single_data
