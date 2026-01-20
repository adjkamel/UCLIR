# UCLIR

This repository contian code of the paper: UCLIR: Unsupervised Continual Learning using Independent Representations

## Environment

* Python 3.8.2
* PyTorch 3.9.16
* CUDA 12.0

## Data

MNIST Digits and CIFAR-10 datasets must follow below hierarchy with images in PNG format:

```
mnistD/                       
    train/                    
       0/ 
       1/
       ...
     test/                     
       0/               
       1/
      ...
cifar10
    train/                    
       airplane/ 
       automobile/
       ...
     test/                     
       airplane/               
       automobile/
      ...     
```
In the case of 5-Datasets, each dataset (mnist, notMNIST, SVHN, Fashion-MNIST,  CIFAR-10) must follow similar format like mnist and CIFAR-10 above, then put all the training data folders of all the datasets in one train/ folder, and all the testing data folders of all the datasets in one test/folder. Since notMNIST dataset has the same class names as MNIST, rename the class folders as n0, n1,..., n9. After puting all together, it is considered as one dataset with 5 tasks, the heirarchy should be like this:

```
five_data
    train/                    
       0/
       1/
       ...
       n0/ 
       n1/
       ...
       A/ 
       B/
       ...
       Tshirt_top/ 
       Trouser/
       ...
       airplane/ 
       automobile/
       ...
     test/                     
       0/ 
       1/
       ...
       n0/ 
       n1/
       ...
       A/ 
       B/
       ...
       Tshirt_top/ 
       Trouser/
       ...
       airplane/ 
       automobile/
       ...
```

In the case of Tiny ImageNet, the class folders shoud be named from 0 to 199 (200 classes), each class folder contain the images of one class of the dataset.

```
tinyImagenet
    train/                    
       0/
       1/
       ...
       199/ 
     test/                     
       0/
       1/
       ...
       199/ 
```
## Variable to change for training and evaluation in main.py
```
EXPERIMENT = 3   # 1=5MNIST, 2=5Datasets,  3=cifar 10
ENCODER = "SideNets"  # LevelNets  SideNets
lear_rep=True # True: train autoencoder for representation learning, False: evval must True for evaluation only
eval=False      # True: evaluation, False: lin_class, TIL, CIL vlaues (True of False ) has no efffect
lin_class=True  # True:  linear classifer evaluation,  False : prototype evaluation
TIL = True      # True:  Eval on TIL 
CIL = False     # True:  Eval on CIL
rat=1.0  #### samples per class when building prototypes
lamb=2
epochs_rep = 50  # learning rate for training the autoencoders
epochs_cil = 150 # Epochs for training the linear classifier for CIL
epochs_til = 150 # Epochs for  training the linear classifier for TIL
BATCH = 32 
lr_rep = 0.001 
lr_cil =1e-3      # learning rate for training the linear classifier for CIL 
lr_til =1e-3      # learning rate for training the linear classifier for TIL
```
## Continual represetnation learning
Create checkpoints/ folder
When training the represetnations using EWC either for LevelNets or SideNets, the parameters should be changed accordingly:
```
EXPERIMENT = 1    # 1=5MNIST, 2=5Datasets,  3=cifar 10
ENCODER = "SideNets"  # LevelNets  SideNets
lear_rep=True #  True to train the autoencoders
```
Then run:
```
python main.py
```
After traing the represetnations, in the checkpoint folder the learnt represetnat for LevelNets will be :
```
For MNIST: exp id =1
    LevelNets_exp1_task1.pth
    ...
    LevelNets_exp1_task5.pth
    SideNets_exp1_task1.pth
    ...
    SideNets_exp1_task5.pth
    
For 5-Datasets: exp id =2
    LevelNets_exp2_task1.pth
    ...
    LevelNets_exp2_task5.pth
    SideNets_exp2_task1.pth
    ...
    SideNets_exp2_task5.pth

For CIFAR-10 : exp id =3
    LevelNets_exp3_task1.pth
    ...
    LevelNets_exp3_task5.pth
    SideNets_exp3_task1.pth
    ...
    SideNets_exp3_task5.pth
```

### Linear Classifier
Change the variables accordingly:
```
lear_rep=False 
eval=True 
lin_class=True  
TIL = True      
CIL = True    
```
Then run:
```
python main.py
```

### Prototyping
Change the variables accordingly:
```
lear_rep=False 
eval=True 
lin_class=False  
TIL = True      
CIL = True    
```
Then run: 
```
python main.py
```
