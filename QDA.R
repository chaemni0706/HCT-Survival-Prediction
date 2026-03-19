# Load required libraries
library(MASS)       # For QDA implementation
library(caret)      # For confusion matrix and model evaluation
library(ggplot2)    # For visualization
library(pROC)       # For ROC curve and AUC calculation

# Load the dataset
data <- read.csv("train.csv")

# Check the structure of the data
str(data)

# Ensure 'efs' is a factor (target variable for classification)
data$efs <- as.factor(data$efs)

# Split the original data into training and testing sets
set.seed(123)  # For reproducibility
trainIndex <- createDataPartition(data$efs, p = 0.8, list = FALSE)
trainData <- data[trainIndex, ]
testData <- data[-trainIndex, ]

# Train a QDA model
qda_model <- qda(efs ~ ., data = trainData)

# Make predictions on the test set
qda_predictions <- predict(qda_model, testData)

# Evaluate the model
conf_matrix <- confusionMatrix(qda_predictions$class, testData$efs)

# Print the confusion matrix and accuracy
print(conf_matrix)

# Hyperparameter tuning for QDA (if needed)
# Note: QDA in R does not have direct hyperparameters like other models, 
# but preprocessing (e.g., scaling) might influence performance.

# Visualization: Plot decision boundaries (optional for 2 features)
# Automatically select the first two numerical features
num_features <- sapply(trainData, is.numeric)
feature_names <- names(trainData)[num_features][1:2]

feature1 <- feature_names[1]
feature2 <- feature_names[2]

plot_data <- trainData[, c(feature1, feature2, "efs")]

ggplot(plot_data, aes_string(x = feature1, y = feature2, color = "efs")) +
  geom_point(size = 2) +
  ggtitle("QDA Decision Boundary Visualization") +
  theme_minimal()

# Visualization of performance
predicted_prob <- qda_predictions$posterior
predicted_class <- as.numeric(qda_predictions$class)
true_class <- as.numeric(testData$efs)

roc_curve <- roc(true_class, predicted_class)
auc <- auc(roc_curve)

print(paste("AUC: ", auc))

# Plot the ROC Curve
plot(roc_curve, main = "ROC Curve for QDA", col = "blue", lwd = 2)
