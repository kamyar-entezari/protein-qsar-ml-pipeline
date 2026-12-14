from sklearn.model_selection import train_test_split

def make_split(X, y):
    x_train, x_test, y_train, y_test = train_test_split(X, y,
                                                        test_size=0.2,
                                                        shuffle=True,
                                                        stratify=y,
                                                        random_state=42)
    
    return x_train, x_test, y_train, y_test