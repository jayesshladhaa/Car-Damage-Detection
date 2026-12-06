import torch
from torch import nn as nn
from torchvision import models,transforms
from PIL import Image

class_names = ['Front Breakage', 'Front Crushed', 'Front Normal', 'Rear Breakage', 'Rear Crushed', 'Rear Normal']
trained_model = None

class CarClassificationwithResNet(nn.Module):
    def __init__(self,num_classes,dropout_rate = .2):
        super().__init__()
        self.model = models.resnet50(weights = 'DEFAULT')
        
        for param in self.model.parameters():
            param.requires_grad = False
            
        for param in self.model.layer4.parameters():
            param.requires_grad = True
            
        in_features = self.model.fc.in_features
        
        self.model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features,num_classes)
        )
        
    def forward(self,x):
        x = self.model(x)
        return x

def predict(image_file):

    image = Image.open(image_file).convert("RGB")
    
    
    print("Transforms:", transforms)
    print("Normalize:", transforms.Normalize)
    print("Callable:", callable(transforms.Normalize))
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image_tensor = transform(image).unsqueeze(0)

    # Continue with your existing model prediction code
    
    global trained_model
    
    
    if trained_model is None:
        trained_model = CarClassificationwithResNet(num_classes=len(class_names))
        state_dict = torch.load('model/saved_resnet50.pth',map_location='cpu')
        trained_model.load_state_dict(state_dict)
        
    trained_model.eval()
        
    with torch.no_grad():
        output = trained_model(image_tensor)
        _, predicted_class = torch.max(output, 1)
        return class_names[predicted_class.item()]
        
        