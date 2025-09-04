/*
        Anish Yalavarthi
        Pattern Recognition and Computer Vision
        CS 5330
        Spring 2025
*/

// Including all the directories required for the project
#include <stdio.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>

// Function to perform K-Means clustering on the image
void kmeans_clustering(cv::Mat& frame, int k=2, int max_iter=100, float epsilon=1.0) {
    // Reshaping the image to a 2D matrix (pixels as rows and 3 values for each color channel)
    cv::Mat data = frame.reshape(1, frame.total());
    data.convertTo(data, CV_32F);  // Converting to float for K-Means

    // Initializing the labels and centroids for K-Means
    cv::Mat labels, centers;
    cv::kmeans(data, k, labels, cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, max_iter, epsilon), 3, cv::KMEANS_RANDOM_CENTERS, centers);

    // Reshaping labels back to the image shape
    labels = labels.reshape(1, frame.rows);

    // Create the output image where each pixel will be replaced by the centroid
    cv::Mat clustered_image(frame.size(), frame.type());

    // Looping over all the elements
    for (int i = 0; i < frame.rows; i++) {
        for (int j = 0; j < frame.cols; j++) {
            int cluster_idx = labels.at<int>(i, j);  // Get the cluster index for each pixel
            cv::Vec3b& pixel = clustered_image.at<cv::Vec3b>(i, j);
            // Assigning the corresponding centroid color to the pixel
            pixel[0] = (uchar)centers.at<float>(cluster_idx, 0);  // Blue
            pixel[1] = (uchar)centers.at<float>(cluster_idx, 1);  // Green
            pixel[2] = (uchar)centers.at<float>(cluster_idx, 2);  // Red
        }
    }

    // Updating the original frame with the clustered result
    frame = clustered_image;
}

int main(int argc, char *argv[]) {
    cv::VideoCapture *capdev;

    // Opening the video device to capture the video (1 is typically for an external camera)
    capdev = new cv::VideoCapture(1);

    // Checking if the device delivers an image
    if (!capdev->isOpened()) {
        printf("Unable to open video device\n");
        return (-1);
    }

    // Inintializing the frame and destination matrices
    cv::Mat frame,dst;

    // Generating infinite loop to continuously stream the video
    for (;;) {
        *capdev >> frame; // Get a new frame from the camera, treat as a stream

        // Checking if the frame is empty
        if (frame.empty()) {
            printf("frame is empty\n");
            break;
        }

        cv::namedWindow("Orignial Video", 1);
        cv::imshow("Original Video", frame);

        // Define kernel size and sigma for Gaussian blur
        cv::Size kernelSize(5, 5);  // 5x5 kernel
        double sigmaX = 1.5;        // Standard deviation in X direction
        double sigmaY = 1.5;        // Standard deviation in Y direction

        // Apply Gaussian blur
        cv::GaussianBlur(frame, frame, kernelSize, sigmaX, sigmaY);

        // Applying K-Means clustering to the frame with k=2
        kmeans_clustering(frame, 2);

        cv::cvtColor(frame,frame,cv::COLOR_BGR2GRAY);
        cv::bitwise_not(frame,dst);

        // Binarize the k-means output
        cv::Mat binary(dst.rows, dst.cols, CV_8UC1);
        for ( int i=0; i<dst.rows;i++){
            for ( int j=0;j<dst.cols;j++){
                uchar pixel = dst.at<uchar>(i,j);
                if (int(pixel) < 100){
                    pixel = (uchar)0;
                }
                else{
                    pixel = (uchar)255;
                }
                binary.at<uchar>(i,j) = pixel;
            }
        }

        // Display the threshold video
        cv::namedWindow("Threshold Video", 2);
        cv::imshow("Threshold Video", dst);


        // Check for a key press, and if it's 'q', exit the loop
        char key = cv::waitKey(10);
        if (key == 'q') {
            break;
        }
    }

    delete capdev;
    return 0;
}
