/*
        Anish Yalavarthi
        Pattern Recognition and Computer Vision
        CS 5330
        Spring 2025
*/

// Including the standard libraries
#include <stdio.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
#include <random>
#include <fstream>
#include <string>
#include <sstream>
#include <cmath>

// K-Means clustering function
cv::Mat kmeans_clustering(cv::Mat& frame, int k = 2) {
    cv::Mat data = frame.reshape(1, frame.total());
    data.convertTo(data, CV_32F);
    cv::Mat labels, centers;
    cv::kmeans(data, k, labels, cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 100, 1.0), 3, cv::KMEANS_RANDOM_CENTERS, centers);
    labels = labels.reshape(1, frame.rows);
    cv::Mat clustered_image(frame.size(), frame.type());

    for (int i = 0; i < frame.rows; i++) {
        for (int j = 0; j < frame.cols; j++) {
            int cluster_idx = labels.at<int>(i, j);
            cv::Vec3b& pixel = clustered_image.at<cv::Vec3b>(i, j);
            pixel[0] = (uchar)centers.at<float>(cluster_idx, 0);
            pixel[1] = (uchar)centers.at<float>(cluster_idx, 1);
            pixel[2] = (uchar)centers.at<float>(cluster_idx, 2);
        }
    }
    return clustered_image;
}

// Generating a random color palette
std::vector<cv::Vec3b> generate_color_palette(int size) {
    std::vector<cv::Vec3b> palette(size);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(0, 255);
    for (int i = 0; i < size; i++) {
        palette[i] = cv::Vec3b(dis(gen), dis(gen), dis(gen));
    }
    return palette;
}

// Feature computation struct
struct RegionFeatures {
    cv::Mat binary_square; // Fixed-size square binary image (e.g., 32x32)
};

// Database entry struct
struct DBEntry {
    std::string label;
    cv::Mat binary_square; // Feature vector as a binary square image
};

// Compute region features using oriented bounding box
RegionFeatures compute_region_features(const cv::Mat& binary, const cv::Mat& labels, int region_id, const cv::Mat& stats) {
    RegionFeatures features;

    // Collect region points
    std::vector<cv::Point> region_points;
    for (int y = 0; y < labels.rows; y++) {
        for (int x = 0; x < labels.cols; x++) {
            if (labels.at<int>(y, x) == region_id) {
                region_points.push_back(cv::Point(x, y));
            }
        }
    }

    // Compute oriented bounding box
    cv::RotatedRect oriented_bbox = cv::minAreaRect(region_points);
    cv::Point2f vertices[4];
    oriented_bbox.points(vertices);

    // Define fixed-size square (e.g., 32x32)
    const int square_size = 32;
    cv::Point2f dst_vertices[4] = {
        cv::Point2f(0, 0),
        cv::Point2f(square_size - 1, 0),
        cv::Point2f(square_size - 1, square_size - 1),
        cv::Point2f(0, square_size - 1)
    };

    // Compute perspective transform and warp the region
    cv::Mat transform = cv::getPerspectiveTransform(vertices, dst_vertices);
    cv::Mat warped;
    cv::warpPerspective(binary, warped, transform, cv::Size(square_size, square_size), cv::INTER_NEAREST);
    features.binary_square = warped.clone();

    return features;
}

// Load database
std::vector<DBEntry> load_database() {
    std::vector<DBEntry> db;
    std::ifstream file("object_db1.txt");
    if (!file.is_open()) {
        std::cerr << "Error: Could not open object_db.txt\n";
        return db;
    }

    std::string line;
    const int square_size = 32;
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string label, binary_data;
        std::getline(ss, label, ',');
        std::getline(ss, binary_data);

        // Reconstruct binary square from string
        std::vector<uchar> values;
        std::stringstream binary_ss(binary_data);
        int val;
        while (binary_ss >> val) {
            values.push_back((uchar)val);
        }

        cv::Mat binary_square(square_size, square_size, CV_8UC1);
        for (int i = 0; i < square_size * square_size; i++) {
            binary_square.at<uchar>(i / square_size, i % square_size) = values[i];
        }

        DBEntry entry = {label, binary_square};
        db.push_back(entry);
    }
    file.close();
    return db;
}

// SSD distance metric
double ssd_distance(const cv::Mat& img1, const cv::Mat& img2) {
    cv::Mat diff;
    cv::absdiff(img1, img2, diff); // Absolute difference
    diff.convertTo(diff, CV_32F);   // Convert to float for squaring
    diff = diff.mul(diff);          // Square the differences
    cv::Scalar sum = cv::sum(diff); // Sum all squared differences
    return sum[0];                  // Return SSD
}

// Classify feature vector
std::string classify_object(const RegionFeatures& features, const std::vector<DBEntry>& db, double threshold = 10000.0) {
    if (db.empty()) return "No DB";

    double min_dist = ssd_distance(features.binary_square, db[0].binary_square);
    std::string best_label = db[0].label;

    for (size_t i = 1; i < db.size(); i++) {
        double dist = ssd_distance(features.binary_square, db[i].binary_square);
        if (dist < min_dist) {
            min_dist = dist;
            best_label = db[i].label;
        }
    }

    if (min_dist > threshold) return "Unknown";
    return best_label;
}

// Save features to database
void save_features_to_db(const std::string& label, const RegionFeatures& features) {
    std::ofstream file("object_db1.txt", std::ios::app);
    if (file.is_open()) {
        file << label << ",";
        for (int i = 0; i < features.binary_square.rows; i++) {
            for (int j = 0; j < features.binary_square.cols; j++) {
                file << (int)features.binary_square.at<uchar>(i, j) << " ";
            }
        }
        file << "\n";
        file.close();
        std::cout << "Saved features for '" << label << "' to object_db1.txt\n";
    } else {
        std::cerr << "Error: Could not open object_db1.txt for writing\n";
    }
}

// Build confusion matrix
void update_confusion_matrix(std::vector<std::vector<int>>& cm, const std::string& true_label, const std::string& pred_label) {
    std::vector<std::string> classes = {"spoon", "earbuds case", "joystick", "adapter", "water bottle", "Unknown"};
    int true_idx = -1, pred_idx = -1;
    for (int i = 0; i < classes.size(); i++) {
        if (true_label == classes[i]) true_idx = i;
        if (pred_label == classes[i]) pred_idx = i;
    }
    if (true_idx != -1 && pred_idx != -1) {
        cm[true_idx][pred_idx]++;
    }
}

// Print confusion matrix
void print_confusion_matrix(const std::vector<std::vector<int>>& cm) {
    std::vector<std::string> classes = {"spoon", "earbuds case", "joystick", "adapter", "water bottle", "Unknown"};
    std::cout << "\nConfusion Matrix:\n    ";
    for (const auto& c : classes) std::cout << c << "\t";
    std::cout << "\n";
    for (int i = 0; i < cm.size(); i++) {
        std::cout << classes[i] << " ";
        for (int j = 0; j < cm[i].size(); j++) {
            std::cout << cm[i][j] << "\t";
        }
        std::cout << "\n";
    }
}

int main(int argc, char *argv[]) {
    cv::VideoCapture *capdev = new cv::VideoCapture(1);
    if (!capdev->isOpened()) {
        printf("Unable to open video device\n");
        return -1;
    }

    std::vector<cv::Vec3b> color_palette = generate_color_palette(256);
    std::vector<DBEntry> object_db = load_database();
    cv::Mat frame, k_res;

    // Initialize 5x5 confusion matrix
    std::vector<std::vector<int>> confusion_matrix(5, std::vector<int>(5, 0));

    for (;;) {
        *capdev >> frame;
        if (frame.empty()) {
            printf("frame is empty\n");
            break;
        }

        k_res = kmeans_clustering(frame, 2);
        cv::Mat gray;
        cv::cvtColor(k_res, gray, cv::COLOR_BGR2GRAY);
        cv::Mat invert;
        cv::bitwise_not(gray, invert);
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
        cv::Mat close_img;
        cv::morphologyEx(invert, close_img, cv::MORPH_CLOSE, kernel);

        cv::Mat binary(close_img.rows, close_img.cols, CV_8UC1);
        for (int i = 0; i < close_img.rows; i++) {
            for (int j = 0; j < close_img.cols; j++) {
                uchar pixel = close_img.at<uchar>(i, j);
                binary.at<uchar>(i, j) = (int(pixel) < 100) ? (uchar)0 : (uchar)255;
            }
        }

        cv::namedWindow("Thresholded Video", 1);
        cv::imshow("Thresholded Video", binary);

        cv::Mat labels, stats, centroids;
        int num_labels = cv::connectedComponentsWithStats(binary, labels, stats, centroids, 8, CV_32S);

        const int min_area = 500;
        const int max_regions = 5;
        std::vector<int> valid_labels;

        for (int i = 1; i < num_labels && valid_labels.size() < max_regions; i++) {
            int area = stats.at<int>(i, cv::CC_STAT_AREA);
            if (area >= min_area) {
                valid_labels.push_back(i);
            }
        }

        cv::Mat region_map = cv::Mat::zeros(frame.size(), CV_8UC3);
        for (int y = 0; y < binary.rows; y++) {
            for (int x = 0; x < binary.cols; x++) {
                int label = labels.at<int>(y, x);
                for (size_t idx = 0; idx < valid_labels.size(); idx++) {
                    if (label == valid_labels[idx]) {
                        region_map.at<cv::Vec3b>(y, x) = color_palette[idx];
                        break;
                    }
                }
            }
        }

        std::vector<RegionFeatures> feature_vectors(valid_labels.size());
        for (size_t idx = 0; idx < valid_labels.size(); idx++) {
            int label = valid_labels[idx];
            feature_vectors[idx] = compute_region_features(binary, labels, label, stats);

            // Draw OBB for visualization (recomputed since not stored in features)
            std::vector<cv::Point> region_points;
            for (int y = 0; y < labels.rows; y++) {
                for (int x = 0; x < labels.cols; x++) {
                    if (labels.at<int>(y, x) == label) {
                        region_points.push_back(cv::Point(x, y));
                    }
                }
            }
            cv::RotatedRect oriented_bbox = cv::minAreaRect(region_points);
            cv::Point2f vertices[4];
            oriented_bbox.points(vertices);
            for (int i = 0; i < 4; i++) {
                cv::line(region_map, vertices[i], vertices[(i + 1) % 4], cv::Scalar(0, 255, 0), 2);
            }

            int left = stats.at<int>(label, cv::CC_STAT_LEFT);
            int top = stats.at<int>(label, cv::CC_STAT_TOP);
            std::string class_label = classify_object(feature_vectors[idx], object_db);
            cv::putText(region_map, class_label, cv::Point(left, top - 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
        }

        cv::namedWindow("Region Map", 2);
        cv::imshow("Region Map", region_map);

        char key = cv::waitKey(10);
        if (key == 'q') {
            break;
        }
        else if (key == 'n') {
            std::cout << "Entering training mode...\n";
            for (size_t idx = 0; idx < valid_labels.size(); idx++) {
                std::string label;
                std::cout << "Enter label for Region " << idx + 1 << " (or 'skip' to skip): ";
                std::getline(std::cin, label);
                if (label.empty() || label == "skip") {
                    std::cout << "Skipping Region " << idx + 1 << "\n";
                    continue;
                }
                save_features_to_db(label, feature_vectors[idx]);
                object_db = load_database();
            }
            std::cout << "Training mode complete.\n";
        }
        else if (key == 't') { // Testing mode
            std::cout << "Entering testing mode...\n";
            for (size_t idx = 0; idx < valid_labels.size(); idx++) {
                std::string true_label;
                std::string pred_label = classify_object(feature_vectors[idx], object_db);
                std::cout << "Region " << idx + 1 << " classified as: " << pred_label 
                          << "\nEnter true label : ";
                std::getline(std::cin, true_label);
                update_confusion_matrix(confusion_matrix, true_label, pred_label);
            }
            std::cout << "Testing mode complete.\n";
            print_confusion_matrix(confusion_matrix);
        }
        else if (key == 's') { // Save frame for report
            static int save_count = 0;
            std::string filename = "test_image_" + std::to_string(save_count++) + ".png";
            cv::imwrite(filename, region_map);
            std::cout << "Saved " << filename << "\n";
        }
    }

    print_confusion_matrix(confusion_matrix);
    delete capdev;
    return 0;
}