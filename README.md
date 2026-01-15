# UCLIR

This repository contian code of the paper: UCLIR: Unsupervised Continual Learning using Independet Representations

## Environment

* Python 3.8.2
* PyTorch 3.9.16
* CUDA 12.0

## Data



For MNIST Digits and CIFAR-10 datasets must follow below hierarchy with images in PNG format:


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

For 5-Datasets, each dataset (mnist, notMNIST, SVHN, Fashion-MNIST,  CIFAR-10) must follow similar format like mnist and CIFAR-10 above, then put all the training data folders of all the datasets in one train/ folder, and all the testing data folders of all the datasets in one test/folder. Since notMNIST dataset has the same class names as MNIST, rename the class folders as n0, n1,..., n9. After puting all together, it is considered as one dataset with 5 tasks, the heirarchy should be like this:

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



## Continual Represetnation learning

When training the represetnations using EWC either for LevelNets or SideNets, the parameters should be changed in the main file 

EXPERIMENT = 3   # 1=5MNIST, 2=5Datasets,  3=cifar 10
ENCODER = "LevelNets"  # or LevelNets  SideNets
lear_rep=True # train linear represetnations
eval=False # no evaluation yet
rat=1.0  #### samples per class when building prototypes
lamb=2
epochs_rep = 50 
BATCH = 32
lr_rep = 0.001


### Linear Classifier
After 


### Prototyping
