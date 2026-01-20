# main.py – Continual learning with FIXED EWC computation

import torch
from pathlib import Path
from dataloader import create_continual_loaders
from train_test import * 
from models import LevelNets, SideNets
import random
from torch.utils.data import ConcatDataset, DataLoader
import torch.nn as nn
import torch.optim as optim

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------

EXPERIMENT = 3   # 1=MNIST, 2=5Datasets,  3=cifar-10,  4=Tiny ImageNet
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



CHECKPOINTS = Path("./checkpoints")
CHECKPOINTS.mkdir(exist_ok=True)

def print_config():

    print(f"Experiment ID     : {EXPERIMENT}")
    print("Datasets:")
    print("  1 : 5-Splits MNIST")
    print("  2 : 5-Splits CIFAR-10")
    print("  3 : 5-Datasets")
    print("  3 : 10-Splits Tiny ImageNet")

    print("\nModel")
    print(f"  Encoder         : {ENCODER}")

    print("\nTraining Modes")
    print(f"  Representation : {lear_rep}")
    print(f"  Linear Classifier: {lin_class}")
    print(f"  TIL Enabled     : {TIL}")
    print(f"  CIL Enabled     : {CIL}")
    print(f"  Evaluation Mode : {eval}")

    print("\nHyperparameters")
    print(f"  Prototype ratio : {rat}")
    print(f"  Lambda          : {lamb}")
    print(f"  Epochs (Rep)    : {epochs_rep}")
    print(f"  Epochs (CIL)    : {epochs_cil}")
    print(f"  Epochs (TIL)    : {epochs_til}")
    print(f"  Batch size      : {BATCH}")
    print(f"  LR (Rep)        : {lr_rep}")
    print(f"  LR (CIL)        : {lr_cil}")

    print("="*60 + "\n")




# -----------------------------------------------------------------------

def get_model(name, grayscale=True,feat_map=32):
    if grayscale==True:
        channels=1
    else:
        channels=3
    if name == "LevelNets":
        return LevelNets(channels, feat_map).to(DEVICE), "LevelNets"
    if name == "SideNets":
        return SideNets(channels, feat_map).to(DEVICE), "SideNets"
    
    #return TransformerAutoencoder(img_size=32, patch_size=4, embed_dim=64).to(DEVICE), "Transformer"

def make_loader(cfg, train):
    cfg["train"] = train
    return create_continual_loaders(cfg=cfg, batch_size=BATCH, shuffle=train)


def get_tasks(experiment):
    if experiment == 1:  # 5MNIST
        
        datasets_classes = {str(i): i for i in range(10)}

      
        classes = list(range(10))

        #  index to  class name
        index_to_class = {v: k for k, v in datasets_classes.items()}

        return {
            i+1: {
                "name": "mnistD",  #### folder path
                "img_size": 28,
                "selected_classes": {index_to_class[idx]: idx for idx in classes[i*2:(i+1)*2]},
                "permute": False,
                "train": True,
                "grayscale": True,
                "feat_map": 32,
                "root": "./"
            }
            for i in range(5)
        }
        
   
    if experiment == 2:  # 5 Datasets
        
        datasets_classes={"0":0,"1":1,"2":2,"3":3,"4":4,"5":5,"6":6,"7":7,"8":8,"9":9,
                    "n0":10,"n1":11,"n2":12,"n3":13,"n4":14,"n5":15,"n6":16,"n7":17,"n8":18,"n9":19,
                    "A":20,"B":21,"C":22,"D":23,"E":24,"F":25,"G":26,"H":27,"I":28,"J":29,
                    "Tshirt_top":30,"Trouser":31,"Pullover":32,"Dress":33,"Coat":34,"Sandal":35,"Shirt":36,"Sneaker":37,"Bag":38,"Ankle_boot":39,
                    'airplane':40, 'automobile':41, 'bird':42, 'cat':43, 'deer':44, 'dog':45, 'frog':46, 'horse':47, 'ship':48, 'truck':49}
        
        classes = list(range(50))
    

        
        index_to_class = {v: k for k, v in datasets_classes.items()} # Reverse mapping: index to class name


        
        grey=[True,True,True,True, True]
        
        img_sizes=[32,32,32,32,32]
        return {
            i+1: {  
                "name": "five_data",  #### folder path
                "img_size": img_sizes[i],
                "selected_classes": {index_to_class[idx]: idx for idx in classes[i*10:(i+1)*10]}, # all classes, all datasts have 10 classes
                "permute": False,
                "train": True,
                "grayscale": grey[i],
                "feat_map": 32,
                "root": "./"
            }
            for i in range(5)
        }

    if experiment == 3:  # 5 CIFAR 10

        datasets_classes = {'airplane':0, 'automobile':1, 'bird':2, 'cat':3, 'deer':4, 'dog':5, 'frog':6, 'horse':7, 'ship':8, 'truck':9}


        classes = list(range(10))


        
        index_to_class = {v: k for k, v in datasets_classes.items()} # Reverse mapping: index to class name

        # Return dictionary using comprehension, everything computed inline
        return {
            i+1: {
                "name": "cifar10",   #### folder path
                "img_size": 32,
                "selected_classes": {index_to_class[idx]: idx for idx in classes[i*2:(i+1)*2]},  # inline dict
                "permute": False,
                "train": True,
                "grayscale": False,
                "feat_map": 32,
                "root": "./"
            }
            for i in range(5)
        }
    if experiment == 4:  # tinyImagenet

        datasets_classes = {str(i): i for i in range(200)}


        classes = list(range(200))


        # Reverse mapping: index -> class name
        index_to_class = {v: k for k, v in datasets_classes.items()}

        # Return dictionary using comprehension, everything computed inline
        return {
            i+1: {
                "name": "tinyImagenet",
                "img_size": 64,
                "selected_classes": {index_to_class[idx]: idx for idx in classes[i*20:(i+1)*20]},  # inline dict
                "permute": False,
                "train": True,
                "grayscale": False,
                "feat_map": 32,
                "root": "./"
            }
            for i in range(10)
        }

    


def save_model(model, model_name, experiment, task_id):
    fname = f"{model_name}_exp{experiment}_task{task_id}.pth"
    path = CHECKPOINTS / fname
    torch.save(model.state_dict(), path)
    return fname 

def load_model_if_exists(model, model_name, experiment, task_id):
    fname = f"{model_name}_exp{experiment}_task{task_id}.pth"
    path = CHECKPOINTS / fname
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        return True
    return False




def extract_concat_features(model, images):

    model.eval()
    with torch.no_grad():
        outputs = model(images)

        
        n = len(outputs) // 2
        feats = outputs[n:]

        pooled = []
        for f in feats:
            f = F.adaptive_avg_pool2d(f, (2, 2))
            pooled.append(f.flatten(1))
        
        return torch.cat(pooled, dim=1)

def remap_labels(labels, class_map):

    return torch.tensor(
        [class_map[int(l.item())] for l in labels],
        device=labels.device
    )

def train_linear_classifier(model, loader, num_classes, device, epochs=30, lr=1e-3, class_map=None):

    model.eval()  
    for p in model.parameters():
        p.requires_grad = False


    x, _ = next(iter(loader))
    x = x.to(device)
    feat_dim = extract_concat_features(model, x).shape[1]

    classifier = nn.Linear(feat_dim, num_classes).to(device)
    optimizer = optim.Adam(classifier.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for ep in range(epochs):
        total_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            if class_map is not None:
                labels = torch.tensor(
                    [class_map[int(l.item())] for l in labels],
                    device=device
                )

            feats = extract_concat_features(model, imgs)
            logits = classifier(feats)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"[Linear] Epoch {ep+1}/{epochs} | Loss={total_loss/len(loader):.4f}")

    return classifier



def eval_linear_classifier(model, classifier, loader, device, class_map=None):
    model.eval()
    classifier.eval()

    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            if class_map is not None:
                labels = torch.tensor(
                    [class_map[int(l.item())] for l in labels],
                    device=device
                )

            feats = extract_concat_features(model, imgs)
            preds = classifier(feats).argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return 100.0 * correct / total



def main():

    print_config()

    tasks = get_tasks(EXPERIMENT)
    all_prototypes = {}   
    num_tasks = len(tasks)
    diag_acc = {}         


    previous_task_tag = None

    num_tasks = len(tasks)
    
    all_ewc_data = []  ###################  List of (fisher_dict, params_dict) tuples


    print(f"\n -----------------------  Start of Continual Representaion Learning ")

    for task_id in sorted(tasks.keys()):


        print(f"\n -----------------------  Train Task: {task_id}")

        cfg = tasks[task_id]

        print('data configuation',cfg)

        train_loader = make_loader(cfg, train=True)
        test_loader  = make_loader(cfg, train=False)

        model, model_name = get_model(ENCODER, cfg.get("grayscale"),cfg.get("feat_map"))
        
        
        if lear_rep==True:
            # Load previous model if exists
            if previous_task_tag is not None:
                load_path = CHECKPOINTS / f"{model_name}_{previous_task_tag}.pth"
                print(f"Loading previous model: {load_path}")
                model.load_state_dict(torch.load(load_path, map_location=DEVICE))

 
            current_task_tag = f"exp{EXPERIMENT}_task{task_id}" 
            
    
            model_trained = train_autoencoders_independent(
                model=model,
                dataloader=train_loader,
                epochs=epochs_rep,
                device=DEVICE,
                all_ewc_data=all_ewc_data,  # Pass all previous EWC data
                ewc_lambda=lamb,
                learn_rate=lr_rep
            )

            print(f"Computing Fisher for Task {task_id} AFTER training...")
        
            current_ewc = {}
            for branch_name in [b for b in dir(model_trained) if b.startswith("net") or b.startswith("side")]:
                current_ewc[branch_name] = EWC(getattr(model_trained, branch_name), train_loader, DEVICE)
            current_ewc['task_id'] = task_id
            all_ewc_data.append(current_ewc)
            print(f"Fisher for Task {task_id} stored. Total tasks in memory: {len(all_ewc_data)}")

       
            save_model(model_trained, model_name, EXPERIMENT, task_id)

        if eval==True and lin_class==False:  ############### construct prototypes in case of fully unsupervised evaluation

            
            prototypes = build_class_prototypes(model, train_loader, DEVICE, ratio=rat)
            all_prototypes[task_id] = prototypes

            acc = test_with_prototypes(model, test_loader, prototypes, DEVICE)
            diag_acc[task_id] = acc
            print(f"ACC({task_id}:{task_id}) = {acc:.2f}%")

        current_task_tag = f"exp{EXPERIMENT}_task{task_id}" 
        previous_task_tag = current_task_tag

    print("-------- End of Continual Representaion Learning \n")



 
    if eval==True:

        print("---------------- Evlauation ")

        if lin_class==True:

            print("---------------- Linear Classifier Evlauation ")

            if CIL==True: 


                cil_acc = {}

                for task_id in sorted(tasks.keys()):

                    print(f"\n--- After Task {task_id} ---")

                    model, model_name = get_model(
                        ENCODER,
                        tasks[task_id]["grayscale"],
                        tasks[task_id]["feat_map"]
                    )

                    model.load_state_dict(torch.load(
                        CHECKPOINTS / f"{model_name}_exp{EXPERIMENT}_task{task_id}.pth",
                        map_location=DEVICE
                    ))
                    model.to(DEVICE)

                    # collect seen classes
                    seen_classes = {}
                    for t in range(1, task_id + 1):
                        seen_classes.update(tasks[t]["selected_classes"])

                    cfg_joint = tasks[1].copy()
                    cfg_joint["selected_classes"] = seen_classes

                    train_loader = make_loader(cfg_joint, train=True)
                    test_loader = make_loader(cfg_joint, train=False)

                    clf = train_linear_classifier(
                        model,
                        train_loader,
                        num_classes=len(seen_classes),
                        device=DEVICE,
                        epochs=epochs_cil,
                        lr=lr_cil
                    )

                    acc = eval_linear_classifier(
                        model,
                        clf,
                        test_loader,
                        DEVICE
                    )

                    cil_acc[task_id] = acc
                    print(f"CIL ACC of task {task_id}: {acc:.2f}%")

                avg_acc = sum(cil_acc.values()) / len(cil_acc)


                for t, a in cil_acc.items():
                    print(f"Task {t}: {a:.2f}%")
                print(f"\n -------------------- Linear Classifier: Average CIL Accuracy = {avg_acc:.2f}%")


            if TIL == True:
                final_task = sorted(tasks.keys())[-1]
                final_model_tag = f"{model_name}_exp{EXPERIMENT}_task{final_task}"
                final_model = get_model(ENCODER, cfg.get("grayscale"),cfg.get("feat_map"))[0]

                final_model.load_state_dict(torch.load(
                    CHECKPOINTS / f"{final_model_tag}.pth",
                    map_location=DEVICE
                ))
                
                til_results = {}
                
                for task_id, cfg in tasks.items():
                    print(f"\n Testing final model on Task {task_id}")
                
                    # Build task-specific test loader
                    test_loader = make_loader(cfg, train=False)
                    train_loader = make_loader(cfg, train=True)
                    
                    num_classes = len(cfg["selected_classes"])
                    global_to_local = {g: i for i, g in enumerate(cfg["selected_classes"].values())}

                    classifier = train_linear_classifier(
                        model=final_model,  
                        loader=train_loader,
                        num_classes=num_classes,
                        device=DEVICE,
                        epochs=epochs_til,
                        lr=lr_til,
                        class_map=global_to_local
                    )
                    
     
                    acc = eval_linear_classifier(
                        final_model, 
                        classifier,
                        test_loader,
                        DEVICE,
                        class_map=global_to_local
                    )
                    
                    til_results[task_id] = acc
                    print(f" -------------------- TIL ACC on task {task_id}: {acc:.2f}%")
            
                avg_til = sum(til_results.values()) / len(til_results)
                print(f"\n  -------------------- Linear Classifier: Average TIL Accuracy: {avg_til:.2f}%")

        else: #### prototype

            print("---------------- Prototyping Evlauation")

            if  TIL == True:

                # Load final model (task T)
                final_task = sorted(tasks.keys())[-1]
                final_model_tag = f"{model_name}_exp{EXPERIMENT}_task{final_task}"
                final_model = get_model(ENCODER, cfg.get("grayscale"),cfg.get("feat_map"))[0]

                final_model.load_state_dict(torch.load(
                    CHECKPOINTS / f"{final_model_tag}.pth",
                    map_location=DEVICE
                ))
                
                final_test_acc = {}

                for task_id in sorted(tasks.keys()):
                    print(f"\n------------------- Testing Final model on task {task_id} ")
                    cfg = tasks[task_id]
                    test_loader = make_loader(cfg, train=False)
                    acc = test_with_prototypes(final_model, test_loader, all_prototypes[task_id], DEVICE)
                    final_test_acc[task_id] = acc
                    print(f" Prototyping TIL ACC(T:{task_id}) = {acc:.2f}%")


                # -------------------------------------------------------------
                # 3) COMPUTE METRICS: ACC and BWT
                # -------------------------------------------------------------

                # ACC
                ACC = sum(final_test_acc[i] for i in final_test_acc) / num_tasks
                print(f"-------------------- Prototyping:  Average TIL Accuracy= {ACC:.2f}%")

      

            if CIL == True:
               
                
                cil_proto_acc = {}

                for task_id in sorted(tasks.keys()):
                    print(f"\n--- Prototype CIL of task {task_id} ---")

                    # -------- Load model at task t --------
                    model, model_name = get_model(
                        ENCODER,
                        tasks[task_id]["grayscale"],
                        tasks[task_id]["feat_map"]
                    )

                    ckpt = CHECKPOINTS / f"{model_name}_exp{EXPERIMENT}_task{task_id}.pth"
                    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
                    model.to(DEVICE)
                    model.eval()

                    # -------- Collect classes up to task t --------
                    seen_classes = {}
                    for t in range(1, task_id + 1):
                        seen_classes.update(tasks[t]["selected_classes"])

                    # -------- Build test loader (joint) --------
                    cfg_joint = tasks[1].copy()
                    cfg_joint["selected_classes"] = seen_classes
                    cfg_joint["train"] = False
                    test_loader = make_loader(cfg_joint, train=False)

                    # -------- Merge prototypes up to task t --------
                    joint_prototypes = {}
                    for t in range(1, task_id + 1):
                        joint_prototypes.update(all_prototypes[t])

                    # -------- Evaluate --------
                    acc = test_with_prototypes(
                        model, test_loader, joint_prototypes, DEVICE
                    )

                    cil_proto_acc[task_id] = acc
                    print(f"CIL Prototype ACC of task {task_id}: {acc:.2f}%")

                # -------- Average CIL accuracy --------
                avg_cil = sum(cil_proto_acc.values()) / len(cil_proto_acc)


                for t, a in cil_proto_acc.items():
                    print(f"Task {t}: {a:.2f}%")
                print(f"\n ---------------- Prototyping: Average CIL Accuracy = {avg_cil:.2f}%")

              



if __name__ == "__main__":
    main()





