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
    double orientation;          // Angle of least central moment (degrees)
    cv::RotatedRect oriented_bbox; // Oriented bounding box
    double percent_filled;       // Area of region / Area of bounding box
    double hw_ratio;             // Height/Width ratio of oriented bounding box
};

// Database entry struct
struct DBEntry {
    std::string label;
    RegionFeatures features;
};

RegionFeatures compute_region_features(const cv::Mat& binary, const cv::Mat& labels, int region_id, const cv::Mat& stats) {
    RegionFeatures features;

    std::vector<cv::Point> region_points;
    for (int y = 0; y < labels.rows; y++) {
        for (int x = 0; x < labels.cols; x++) {
            if (labels.at<int>(y, x) == region_id) {
                region_points.push_back(cv::Point(x, y));
            }
        }
    }

    cv::Moments moments = cv::moments(region_points, true);
    double mu11 = moments.mu11;
    double mu20 = moments.mu20;
    double mu02 = moments.mu02;
    features.orientation = 0.5 * atan2(2 * mu11, mu20 - mu02) * 180 / CV_PI;

    features.oriented_bbox = cv::minAreaRect(region_points);

    double region_area = stats.at<int>(region_id, cv::CC_STAT_AREA);
    double bbox_area = features.oriented_bbox.size.width * features.oriented_bbox.size.height;
    features.percent_filled = region_area / bbox_area;

    double width = features.oriented_bbox.size.width;
    double height = features.oriented_bbox.size.height;
    features.hw_ratio = (height >= width) ? height / width : width / height;

    return features;
}

// Load database and compute standard deviations
std::vector<DBEntry> load_database(std::vector<double>& stdevs) {
    std::vector<DBEntry> db;
    std::ifstream file("object_db.txt");
    if (!file.is_open()) {
        std::cerr << "Error: Could not open object_db.txt\n";
        return db;
    }

    std::vector<double> orientations, percent_filleds, hw_ratios;
    std::string line;
    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string label;
        double orient, pf, hwr;
        std::getline(ss, label, ',');
        ss >> orient; ss.ignore(1, ',');
        ss >> pf; ss.ignore(1, ',');
        ss >> hwr;
        DBEntry entry;
        entry.label = label;
        entry.features.orientation = orient;
        entry.features.percent_filled = pf;
        entry.features.hw_ratio = hwr;
        db.push_back(entry);
        orientations.push_back(orient);
        percent_filleds.push_back(pf);
        hw_ratios.push_back(hwr);
    }
    file.close();

    auto compute_stdev = [](const std::vector<double>& data) {
        double mean = 0, variance = 0;
        for (double val : data) mean += val;
        mean /= data.size();
        for (double val : data) variance += (val - mean) * (val - mean);
        variance /= data.size();
        return std::sqrt(variance);
    };

    stdevs = {compute_stdev(orientations), compute_stdev(percent_filleds), compute_stdev(hw_ratios)};
    return db;
}

// Scaled Euclidean distance
double scaled_euclidean_distance(const RegionFeatures& f1, const RegionFeatures& f2, const std::vector<double>& stdevs) {
    double d_orient = (f1.orientation - f2.orientation) / (stdevs[0] + 1e-6);
    double d_pf = (f1.percent_filled - f2.percent_filled) / (stdevs[1] + 1e-6);
    double d_hwr = (f1.hw_ratio - f2.hw_ratio) / (stdevs[2] + 1e-6);
    return std::sqrt(d_orient * d_orient + d_pf * d_pf + d_hwr * d_hwr);
}

// Classify feature vector
std::string classify_object(const RegionFeatures& features, const std::vector<DBEntry>& db, const std::vector<double>& stdevs, double threshold = 1.5) {
    if (db.empty()) return "No DB";

    double min_dist = scaled_euclidean_distance(features, db[0].features, stdevs);
    std::string best_label = db[0].label;

    for (size_t i = 1; i < db.size(); i++) {
        double dist = scaled_euclidean_distance(features, db[i].features, stdevs);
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
    std::ofstream file("object_db.txt", std::ios::app);
    if (file.is_open()) {
        file << label << "," 
             << features.orientation << "," 
             << features.percent_filled << "," 
             << features.hw_ratio << "\n";
        file.close();
        std::cout << "Saved features for '" << label << "' to object_db.txt\n";
    } else {
        std::cerr << "Error: Could not open object_db.txt for writing\n";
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
    std::vector<double> stdevs;
    std::vector<DBEntry> object_db = load_database(stdevs);
    cv::Mat frame, k_res;

    // Initialize 5x5 confusion matrix
    std::vector<std::vector<int>> confusion_matrix(5, std::vector<int>(5, 0));

    // Video recording variables
    cv::VideoWriter video_writer;
    bool is_recording = false;
    int frame_width = (int)capdev->get(cv::CAP_PROP_FRAME_WIDTH);
    int frame_height = (int)capdev->get(cv::CAP_PROP_FRAME_HEIGHT);
    int fps = 30; // Adjust based on your camera's FPS if needed
    std::string video_filename = "detection_output.avi";

    for (;;) {
        *capdev >> frame;
        if (frame.empty()) {
            printf("frame is empty\n");
            break;
        }

        cv::namedWindow("Original Video", 1);
        cv::imshow("Original Video", frame);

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

            cv::Point2f centroid(centroids.at<double>(label, 0), centroids.at<double>(label, 1));
            float angle_rad = feature_vectors[idx].orientation * CV_PI / 180.0;
            int axis_length = 50;
            cv::Point2f axis_end(centroid.x + axis_length * cos(angle_rad), centroid.y + axis_length * sin(angle_rad));
            cv::line(region_map, centroid, axis_end, cv::Scalar(0, 255, 255), 2);

            cv::Point2f vertices[4];
            feature_vectors[idx].oriented_bbox.points(vertices);
            for (int i = 0; i < 4; i++) {
                cv::line(region_map, vertices[i], vertices[(i + 1) % 4], cv::Scalar(0, 255, 0), 2);
            }

            int left = stats.at<int>(label, cv::CC_STAT_LEFT);
            int top = stats.at<int>(label, cv::CC_STAT_TOP);
            std::string pf_text = "PF: " + std::to_string(feature_vectors[idx].percent_filled).substr(0, 4);
            cv::putText(region_map, pf_text, cv::Point(left, top - 10), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);

            std::string class_label = classify_object(feature_vectors[idx], object_db, stdevs);
            cv::putText(region_map, class_label, cv::Point(left, top - 25), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
        }

        // Display the region map
        cv::namedWindow("Region Map", 2);
        cv::imshow("Region Map", region_map);

        // Record the frame if recording is active
        if (is_recording && video_writer.isOpened()) {
            video_writer.write(region_map);
            cv::putText(region_map, "REC", cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2); // Add "REC" indicator
            cv::imshow("Region Map", region_map); // Update display with REC indicator
        }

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
                object_db = load_database(stdevs);
            }
            std::cout << "Training mode complete.\n";
        }
        else if (key == 'r') { // Toggle recording
            if (!is_recording) {
                // Start recording
                video_writer.open(video_filename, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, cv::Size(frame_width, frame_height), true);
                if (!video_writer.isOpened()) {
                    std::cerr << "Error: Could not open video writer\n";
                } else {
                    is_recording = true;
                    std::cout << "Started recording to " << video_filename << "\n";
                }
            } else {
                // Stop recording
                is_recording = false;
                video_writer.release();
                std::cout << "Stopped recording. Video saved as " << video_filename << "\n";
            }
        }
    }

    // Ensure video writer is released if still open
    if (video_writer.isOpened()) {
        video_writer.release();
    }

    delete capdev;
    return 0;
}