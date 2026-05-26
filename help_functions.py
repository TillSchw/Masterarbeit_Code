#Hilfsfunktionen


def getNumberParameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Total params:", total_params)
    print("Trainable params:", trainable_params)