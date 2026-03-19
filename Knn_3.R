# 필요한 패키지 설치
if (!requireNamespace("class", quietly = TRUE)) install.packages("class")
if (!requireNamespace("ggplot2", quietly = TRUE)) install.packages("ggplot2")

# 패키지 로드
library(class)
library(ggplot2)

# 데이터 로드
train_data <- read.csv("train.csv")

# 타겟값 설정
target <- "efs"

# 타겟 변수와 피처 분리
y <- train_data[[target]]
x <- train_data[setdiff(names(train_data), target)]

# 데이터 나누기 (학습: 80%, 테스트: 20%)
set.seed(123)
train_idx <- sample(seq_len(nrow(train_data)), size = 0.8 * nrow(train_data))

x_train <- x[train_idx, ]
y_train <- y[train_idx]

x_test <- x[-train_idx, ]
y_test <- y[-train_idx]

# k-NN 모델 (k=3)
k <- 3
y_pred <- knn(train = x_train, test = x_test, cl = y_train, k = k)

# 정확도 계산
accuracy <- mean(y_pred == y_test)

# 결과 출력
cat("k-NN Accuracy (k=3):", accuracy, "\n")

# 정확도 막대그래프 시각화
accuracy_df <- data.frame(Model = "k-NN (k=3)", Accuracy = accuracy)

ggplot(accuracy_df, aes(x = Model, y = Accuracy)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  geom_text(aes(label = sprintf("%.2f", Accuracy)), vjust = -0.5, size = 5) +
  ylim(0, 1) +
  labs(title = "k-NN Model Accuracy", x = "Model", y = "Accuracy") +
  theme_minimal()
