library(xgboost)
library(pROC)
library(ggplot2)
library(caret)

# 데이터 로드
train <- read.csv("train.csv")

# 데이터 준비
set.seed(123) # 재현성을 위해 설정
train$efs <- as.factor(train$efs) # Target 변수 factor로 변환
index <- createDataPartition(train$efs, p = 0.8, list = FALSE)
train_data <- train[index, ]
test_data <- train[-index, ]

train_x <- as.matrix(train_data[, -which(names(train_data) == "efs")]) # Feature
train_y <- as.numeric(as.character(train_data$efs)) # Target (0/1)

test_x <- as.matrix(test_data[, -which(names(test_data) == "efs")])
test_y <- as.numeric(as.character(test_data$efs))

# XGBoost 모델 학습
dtrain <- xgb.DMatrix(data = train_x, label = train_y)
dtest <- xgb.DMatrix(data = test_x, label = test_y)

params <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  max_depth = 6,
  eta = 0.3,
  gamma = 0,
  colsample_bytree = 0.8,
  min_child_weight = 1,
  subsample = 0.8
)

best_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = 100,
  watchlist = list(train = dtrain, test = dtest),
  early_stopping_rounds = 10,
  verbose = 0
)

# 예측 및 평가
final_pred <- predict(best_model, dtest)
final_pred_binary <- ifelse(final_pred > 0.5, 1, 0)

accuracy <- mean(final_pred_binary == test_y)
cat("Accuracy:", accuracy, "\n")

# Confusion Matrix
conf_matrix <- table(Predicted = final_pred_binary, Actual = test_y)
print(conf_matrix)

# Feature Importance Plot
importance <- xgb.importance(feature_names = colnames(train_x), model = best_model)
xgb.plot.importance(importance_matrix = importance)

# ROC Curve 및 AUC
roc_curve <- roc(test_y, final_pred)
auc <- auc(roc_curve)

ggplot(data = data.frame(FPR = 1 - roc_curve$specificities, TPR = roc_curve$sensitivities)) +
  geom_line(aes(x = FPR, y = TPR), color = "blue") +
  geom_abline(linetype = "dashed", color = "gray") +
  ggtitle(paste("ROC Curve (AUC =", round(auc, 3), ")")) +
  xlab("False Positive Rate") +
  ylab("True Positive Rate")

