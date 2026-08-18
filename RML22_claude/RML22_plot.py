import sys

import numpy as np
import pickle
import datetime
import torch.nn as nn
import torch
from TrainHelper import train_model
from sklearn.model_selection import train_test_split
from CNNArchitecture import CNNArchitecture
import os
import matplotlib.pyplot as plt
import logging
from sklearn.metrics import confusion_matrix

# Turn off warnings
import warnings
warnings.filterwarnings('ignore')
    
    
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

modulationTypes = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM", "PAM4", "GFSK", "CPFSK", "BFM", "DSBAM"]

label_dict = {'QAM16': 0, 'QAM64': 1, '8PSK': 2, 'WBFM': 3, 'BPSK': 4, 'CPFSK': 5, 'AM-DSB': 6, 'GFSK': 7,
              'PAM4': 8, 'QPSK': 9}

DatasetParams = {}
# L = 128
DatasetParams['SNRrange'] = np.arange(-20, 21, 2)
DatasetParams['Modulationtypes'] = ['QAM16', 'QAM64', '8PSK', 'WBFM', 'BPSK', 'CPFSK', 'AM-DSB', 'GFSK', 'PAM4', 'QPSK']
DatasetParams['NumClasses'] = len(DatasetParams['Modulationtypes'])
DatasetParams['datatype'] = 'RML22'
DatasetParams['NumFrames'] = 2000
DatasetParams['frameLength'] = 128
TestParams = {}
TestParams['validation_size'] = 0.2
TestParams['test_BS'] = 1024
TestParams['computing_device'] = torch.device("cuda")
modulation_reordered = ['BPSK', 'QPSK', '8PSK', '16QAM', '64QAM', 'PAM4', 'CPFSK', 'GFSK', 'WBFM', 'AM-DSB']
DatasetParams['NumClasses'] = len(DatasetParams['Modulationtypes'])

modelfile = DatasetParams['datatype']+ '_model.pt'
accuracy = {}
dataset = {}

def calculate_accuracy(model, data, label, batch_size, computing_device, CM_flag):
    model.eval()
    with torch.no_grad():
        n_samples = data.shape[0]
        n_minibatch = int((n_samples + batch_size - 1) / batch_size)
        accuracy = 0
        I = np.arange(n_samples)
        CM_prediction = []
        for i in range(n_minibatch):
            idx = I[batch_size * i:min(batch_size * (i + 1), n_samples)]
            dt = data[idx].to(computing_device)
            lbl = label[idx].numpy()
            output = model(dt)
            output = output.cpu().numpy()
            output = np.argmax(output, axis=1)
            CM_prediction.extend(list(output))
            accuracy += np.sum(output == lbl)
        if CM_flag:
            return accuracy / n_samples, CM_prediction
        else:
            return accuracy / n_samples

datafilename = DatasetParams['datatype'] 
f = open(datafilename, 'rb')
dataset = pickle.load(f, encoding='latin1')
f.close()

print("Dataset loading completed")
#print("Dataset contains the following modulation types and SNRs:", dataset.keys())  

for mod in DatasetParams['Modulationtypes']:
    for snr in DatasetParams['SNRrange']:

        # Load pre-trained model
        modelclass = CNNArchitecture
        if 'model' in globals():
            del model  # deleting it so that pre-loaded model in previous loop iteration doesnt not mess up this one.
        model = modelclass(DatasetParams['NumClasses'])
        model.load_state_dict(torch.load(modelfile))
        model = model.to(TestParams['computing_device'])
        data = dataset[(mod, snr)][0:DatasetParams['NumFrames']]
        label = label_dict[mod]*np.ones((data.shape[0],))
        x_train, x_test, y_train, y_test = train_test_split(data, label,
                                                            test_size=TestParams['validation_size'],
                                                            random_state=1)
        test_data = torch.tensor(x_test).float()
        test_label = torch.tensor(y_test).float()
        accuracy[(mod,snr)] = calculate_accuracy(model, test_data, test_label,
                                                                            TestParams['test_BS'],
                                                                            TestParams['computing_device'],False)
snrs, mods = map(lambda j: sorted(list(set(map(lambda x: x[j], dataset.keys())))), [1, 0])
lowSNR = -4
highSNR = 21
snrrange_confusionmatrix = range(lowSNR,highSNR,2)
X = []
lbl = []
for mod in mods:
        for snr in snrrange_confusionmatrix:
                X.append(dataset[(mod, snr)][0:DatasetParams['NumFrames']])
                for i in range(DatasetParams['NumFrames']):  lbl.append((mod, snr))
del dataset
X = np.vstack(X)
label_val = list(map(lambda x: lbl[x][0], range(len(lbl))))
label = list(map(lambda x: label_dict[x], label_val))
label = np.array(label)
dataset = X[:, :, 0:DatasetParams['frameLength']]
del X
    
x_train, x_test, y_train, y_test = train_test_split(dataset, label, test_size=\
                        TestParams['validation_size'],random_state=1)
test_data = torch.tensor(x_test).float()
test_label = torch.tensor(y_test).float()
acc_dummy, y_pred = calculate_accuracy(model, test_data, test_label, TestParams['test_BS'],\
                        TestParams['computing_device'],True)
# Order of modulations are BPSK, QPSK, 8PSK, 16QAM, 64QAM, PAM4, CPFSK, GFSK, QBFM, AM-DSB
        # We group similar modulation types together in the confusion matrix plots. 
        # Phase senstive ones followed by other digital and then analog modulation types.
label_reordered = [4, 9, 2, 0, 1, 8, 5, 7, 3, 6]
#confusion_mat = confusion_matrix(y_test, y_pred, label_reordered)
confusion_mat = confusion_matrix(y_test, y_pred, labels=label_reordered)
confusion_mat = confusion_mat.astype(float)        

accvsSNR = {}
plt.figure(1,figsize=(10,6))
snridx = 0
accvsSNR = np.zeros((len(DatasetParams['SNRrange']),))
for snr in DatasetParams['SNRrange']:
    for mod in DatasetParams['Modulationtypes']:
        accvsSNR[snridx] = accvsSNR[snridx] + accuracy[mod,snr]
    accvsSNR[snridx] = accvsSNR[snridx]/len(DatasetParams['Modulationtypes'])
    snridx = snridx+1
markerval = 'o'
plt.plot(DatasetParams['SNRrange'],accvsSNR,markerval,markersize=10)

plt.tick_params(top=False,bottom=True,left=True,right=False,labelleft=True,labelbottom=True,length=8,width=3,\
                direction='out')
# plt.legend(legend_text,fontsize=36)
plt.title("Test accuracy",fontsize=20)
plt.xlabel("SNR in dB",fontsize=20)
plt.ylabel("Accuracy",fontsize=20)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

confusionmat_norm = np.zeros(confusion_mat.shape)
for row_idx in np.arange(confusion_mat.shape[0]):
    sum = np.sum(confusion_mat[row_idx])
    for col_idx in np.arange(confusion_mat.shape[1]):
        confusionmat_norm[row_idx][col_idx] = confusion_mat[row_idx][col_idx]/sum
plt.figure(1,figsize=(10,6))

im = plt.imshow(confusionmat_norm, cmap='summer', interpolation='nearest',vmin=0, vmax=1)

width, height = confusionmat_norm.shape
for x in range(width):
    for y in range(height):
        if x==y:

            confusionmat_norm_val_2decimalplaces = "{:0.2f}".format(confusionmat_norm[x][y])
            if confusionmat_norm_val_2decimalplaces == "1.00":
                confusionmat_norm_val_2decimalplaces = "1.0"
            if confusionmat_norm_val_2decimalplaces == "0.00":
                confusionmat_norm_val_2decimalplaces = "0"
            plt.annotate(str(confusionmat_norm_val_2decimalplaces), xy=(y, x), 
                        horizontalalignment='center',
                        verticalalignment='center',fontsize=12)

plt.xticks(np.arange(DatasetParams['NumClasses']), modulation_reordered, rotation=300,fontsize=14)
plt.yticks([], [])
plt.title("Confusion matrix for SNR above -5 dB",fontsize=20)
plt.xlabel('Predicted Class',fontsize=20)
cbar = plt.colorbar(im)
tick_font_size = 14
cbar.ax.tick_params(labelsize=tick_font_size)
plt.yticks(np.arange(DatasetParams['NumClasses']), modulation_reordered, rotation=0,fontsize=14)
plt.ylabel('True Class',fontsize=20)
plt.tight_layout()
plt.show()
