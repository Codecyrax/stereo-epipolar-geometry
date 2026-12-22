/*
 * Author: Zico (codecyrax)
 * Created: 2023 @ TUGraz
 */
#include <iostream>
#include "opencv2/core.hpp"
#ifdef HAVE_OPENCV_XFEATURES2D
#include "opencv2/highgui.hpp"
#include "opencv2/features2d.hpp"
#include "opencv2/xfeatures2d.hpp"
#include "opencv2/calib3d.hpp"
#include "opencv2/imgproc.hpp"

#include <iostream>
#include <fstream>

using namespace cv;
using namespace cv::xfeatures2d;
using std::cout;
using std::endl;

Mat readAndCorrectImg(std::string img_path, std::string file_path, bool rectify = false)
{
    std::cout << "\nRead and Correct Image:" << std::endl;
    bool is_left = false;
    
    // --> Reading image
    if(img_path.find("left") != std::string::npos)
    {
        is_left = true;
        std::cout << " - Reading left image..." << std::endl;
    }
    else
    {
        std::cout << " - Reading right image..." << std::endl;
    }
    
    Mat img = imread( samples::findFile(img_path), IMREAD_GRAYSCALE );

    if( img.empty() )
    {
        std::cout << "Image could not be opend!" << std::endl;
        Mat empty_image;
        return empty_image;
    }

    if(rectify == true)
    {

        // --> Reading file
        std::ifstream file(file_path);
        Mat k_mat(3, 3, CV_32FC1);

        if (file.is_open())
        {
            std::cout << " - Reading calibratin file..." << std::endl;
            std::string current_line;
            std::string current_word;
            int colum_counter = -1;
            int k_mat_colum = -2;
                
            while (std::getline(file, current_line))
            {
                std::stringstream line_stream(current_line);
                int row_count= 0;
                int row_idx = 0;
                int col_idx = 0;
                while (std::getline(line_stream, current_word, ' '))
                {   
                    if (row_count == 0 && current_word.find("left") != std::string::npos && is_left == true)
                    {
                        std::cout << " - Found left camera martix" << std::endl;
                        k_mat_colum = colum_counter;
                    }

                    if (row_count == 0 && current_line.find("right") != std::string::npos && is_left == false)
                    {
                        std::cout << " - Found right camera martix" << std::endl;
                        k_mat_colum = colum_counter;
                    }

                    if (row_count > 0 && colum_counter == k_mat_colum)
                    {
                        float fvalue = std::stof(current_word);
                        k_mat.at<float>(row_idx, col_idx) = fvalue;
                        col_idx++;

                        if ( col_idx == 3 )
                        {
                            col_idx = 0;
                            row_idx++;
                        }
                    }
                    row_count += 1;
                }
                colum_counter += 1;
            }
            file.close();
        } else {
            std::cerr << "Failed to open file: " << file_path << std::endl;
        }

        std::cout << " - Rectifying image\n";
        Mat newCamMat;
        Matx14d dist;
        Matx33d R;
        Matx33d P;
        Mat map1, map2, rect_img;
        Size imgSize = img.size();

        fisheye::estimateNewCameraMatrixForUndistortRectify(k_mat, dist, imgSize, Matx33d::eye(), newCamMat, 1);
        fisheye::initUndistortRectifyMap(k_mat, dist, Matx33d::eye(), newCamMat, imgSize, CV_16SC2, map1, map2);
                
        remap(img, rect_img, map1, map2, INTER_LINEAR);

        img = rect_img;
    }
    return img;
}

// ------------------------------------------------------------------------------------------
// ------------------------------------------------------------------------------------------

void printNrKpt(std::vector<KeyPoint> kpt_1, std::vector<KeyPoint> kpt_2)
{
    std::cout << " - Found " << kpt_1.size() << " Keypoints" << std::endl;
    std::cout << " - Found " << kpt_2.size() << " Keypoints" << std::endl;
}

std::string getFilenameFromPath(std::string inputpath, bool with_extension = false)
{   
    std::string file_with_extension = inputpath.substr(inputpath.find_last_of("/\\") + 1); 

    if( with_extension == true )
    {
        return file_with_extension;
    }
    else
    {
        std::string::size_type const p(file_with_extension.find_last_of('.'));
        std::string file_without_extension = file_with_extension.substr(0, p);
        
        return file_without_extension;
    }
}

 
void saveKeypoints(std::vector<KeyPoint> kpt_1, Mat descriptor_1, 
                    std::vector<KeyPoint> kpt_2, Mat descriptor_2, 
                    std::string file_output_path, std::string file_name,
                    std::string img1_name = "", std::string img2_name = "")
{
    std::cout << " - Saving keypoints into " << file_output_path << std::endl;

    FileStorage fs(file_output_path + file_name + "_" + img1_name + "-" + img2_name + ".yml", FileStorage::WRITE);
    write(fs, "keypoints_1", kpt_1);
    write(fs, "descriptors_1", descriptor_1);
    write(fs, "keypoints_2", kpt_2);
    write(fs, "descriptors_2", descriptor_2);
    fs.release();
}

// ------------------------------------------------------------------------------------------
// ------------------------------------------------------------------------------------------

void saveGoodMatches(std::vector<DMatch> good_matches, std::string file_output_path, std::string file_name,
                    std::string img1_name = "", std::string img2_name = "")
{
    std::cout << " - Saving good matches into " << file_output_path << std::endl;
    FileStorage fs(file_output_path + file_name + "_" + img1_name + "-" + img2_name + ".yml", FileStorage::WRITE);
    write(fs, "good matches", good_matches);
}

 
std::vector<DMatch> matchDescriptors(Mat descriptors1, Mat descriptors2)
{
    // Matching descriptor vectors with a FLANN based matcher
    Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create(DescriptorMatcher::FLANNBASED);
    std::vector< std::vector<DMatch> > knn_matches;
    matcher->knnMatch( descriptors1, descriptors2, knn_matches, 2 );

    // Filter matches using the Lowe's ratio test
    // const float ratio_thresh = 0.485f;
    const float ratio_thresh = 0.4995f;
    std::vector<DMatch> good_matches;
    
    for (size_t i = 0; i < knn_matches.size(); i++)
    {
        if (knn_matches[i][0].distance < ratio_thresh * knn_matches[i][1].distance)
        {
            good_matches.push_back(knn_matches[i][0]);
        }
    }

    return good_matches;
}

void performeDetectionAndMatching(std::string algo_type, Mat img1, Mat img2, int minHessian, 
                                    std::string img_output_path, std::string file_output_path, 
                                    std::string img1_name = "left", std::string img2_name = "right")
{
    std::vector<KeyPoint> keypoints1, keypoints2;
    Mat descriptors1, descriptors2;
    Mat key_ptn_img1, key_ptn_img2;
    Mat img_matches;
    std::vector<DMatch> good_matches;

    std::cout << " - Detect and compute keypoints and descriptors" << std::endl;
    if( algo_type == "SURF")
    {
        Ptr<SURF> detector = SURF::create( minHessian );
        detector->detectAndCompute( img1, noArray(), keypoints1, descriptors1 );
        detector->detectAndCompute( img2, noArray(), keypoints2, descriptors2 );
    }
    else if ( algo_type == "SIFT")
    {
        Ptr<SIFT> detector = SIFT::create();
        detector->detectAndCompute( img1, noArray(), keypoints1, descriptors1 );
        detector->detectAndCompute( img2, noArray(), keypoints2, descriptors2 );
    }
    else if ( algo_type == "ORB")
    {
        Ptr<ORB> detector = ORB::create();
        detector->detectAndCompute( img1, noArray(), keypoints1, descriptors1 );
        detector->detectAndCompute( img2, noArray(), keypoints2, descriptors2 );
    }
    else if (algo_type == "FAST+BREIF")
    {

        Ptr<FastFeatureDetector> detect_fast = FastFeatureDetector::create();
        Ptr<BriefDescriptorExtractor> compute_breif = BriefDescriptorExtractor::create();
        detect_fast->detect( img1, keypoints1 );
        detect_fast->detect( img2, keypoints2 );
        compute_breif->compute( img1, keypoints1, descriptors1 );
        compute_breif->compute( img2, keypoints2, descriptors2 );
    }
    else
    {
        return;
    }
 
    std::cout << " - Draw keypoints into images" << std::endl;
    cv::drawKeypoints(img1, keypoints1, key_ptn_img1, Scalar::all(-1), DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
    cv::drawKeypoints(img2, keypoints2, key_ptn_img2, Scalar::all(-1), DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

    if(algo_type == "ORB" || algo_type == "FAST+BREIF")
    {
        descriptors1.convertTo(descriptors1, CV_32F);
        descriptors2.convertTo(descriptors2, CV_32F);
    }

    saveKeypoints(keypoints1, descriptors1, keypoints2, descriptors2, file_output_path, algo_type, img1_name, img2_name);

    good_matches = matchDescriptors(descriptors1, descriptors2);

    saveGoodMatches(good_matches, file_output_path, algo_type + "_good_matches", img1_name, img2_name);

    // Draw matches
    std::cout << " - Draw good matches into images" << std::endl;
    drawMatches( img1, keypoints1, img2, keypoints2, good_matches, img_matches, Scalar::all(-1),
                Scalar::all(-1), std::vector<char>(), DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS );

    // Save detected matches
    std::cout << " - Saving images to " << img_output_path << std::endl;
    imwrite(img_output_path + algo_type + "-Matches_" + img1_name + "-" + img2_name + ".png", img_matches );
    imwrite(img_output_path + algo_type + "-keypoints_" + img1_name + ".png", key_ptn_img1 );
    imwrite(img_output_path + algo_type + "-keypoints_" + img2_name + ".png", key_ptn_img2 );
    
}

// ------------------------------------------------------------------------------------------
// ------------------------------------------------------------------------------------------

const char* keys =
    "{ help h |           | Print help message. }"
    "{ input1 | left08.png   | Path to input image 1. }"
    "{ input2 | left10.png   | Path to input image 2. }"
    "{ calib | cameracal.txt | Path to camera calibration file. }"
    "{ img_out | images/ | Path to store the images to}"
    "{ file_out | file/ | Path to store the files to}"
    "{ SURF | true | set true to perform}"
    "{ SIFT | true | set true to perform}"
    "{ ORB | true | set true to perform}"
    "{ FB | true | set true to perform}";

int main( int argc, char* argv[] )
{   
    
    // Reading Images
    CommandLineParser parser( argc, argv, keys );
    std::string calib_path = samples::findFile( parser.get<String>("calib") );
    std::string img1_path = samples::findFile( parser.get<String>("input1") );
    std::string img2_path = samples::findFile( parser.get<String>("input2") );
    std::string img_output_path = samples::findFile( parser.get<String>("img_out") );
    std::string file_output_path = samples::findFile( parser.get<String>("file_out") );
    std::string perf_SURF = parser.get<String>("SURF");
    std::string perf_SIFT = parser.get<String>("SIFT");
    std::string perf_ORB = parser.get<String>("ORB");
    std::string perf_FB = parser.get<String>("FB");

    std::cout << "\nPath are set to following: " << std::endl;
    std::cout << " - Calibration \t" << calib_path << std::endl;
    std::cout << " - Image 1 \t"     << img1_path << std::endl;
    std::cout << " - Image 2 \t"     << img2_path << std::endl;
    std::cout << " - Image output "<< img_output_path << std::endl;
    std::cout << " - File output \t" << file_output_path << std::endl;
    std::cout << "\nPerforming follwing Featrue matching algorithms:" << std::endl;
    std::cout << " - SURF = " << perf_SURF << std::endl;
    std::cout << " - SIFT = " << perf_SIFT << std::endl;
    std::cout << " - ORB = " << perf_ORB << std::endl;
    std::cout << " - FAST+BRIEF = " << perf_FB << std::endl;

    Mat img1 = readAndCorrectImg(img1_path, calib_path, true);
    Mat img2 = readAndCorrectImg(img2_path, calib_path, true);

    //Mat img1 = readAndCorrectImg(img1_path, calib_path, false);
    //Mat img2 = readAndCorrectImg(img2_path, calib_path, false);

    std::string img1_name = getFilenameFromPath(img1_path);
    std::string img2_name = getFilenameFromPath(img2_path);    

    if ( img1.empty() || img2.empty() )
    {
        cout << "Could not open or find the image!\n" << endl;
        parser.printMessage();
        return -1;
    } 

    if(perf_SURF == "true")
    {
        std::cout << "\nRunning SURF:" << std::endl;
        int minHessian = 400;
        performeDetectionAndMatching("SURF", img1, img2, minHessian, img_output_path, file_output_path, img1_name, img2_name);
        std::cout << " - Done" << std::endl;
    }

    if(perf_SIFT == "true")
    {
        std::cout << "\nRunning SIFT:" << std::endl;
        int minHessian = 0;
        performeDetectionAndMatching("SIFT", img1, img2, minHessian, img_output_path, file_output_path, img1_name, img2_name);
        std::cout << " - Done" << std::endl;
    }

    if(perf_ORB == "true")
    {
        std::cout << "\nRunning ORB:" << std::endl;
        int minHessian = 0;
        performeDetectionAndMatching("ORB", img1, img2, minHessian, img_output_path, file_output_path, img1_name, img2_name);
        std::cout << " - Done" << std::endl;

    }
    if(perf_FB == "true")
    {
        std::cout << "\nRunning FAST+BRIEF:" << std::endl;
        int minHessian = 0;
        performeDetectionAndMatching("FAST+BREIF", img1, img2, minHessian, img_output_path, file_output_path, img1_name, img2_name);
        std::cout << " - Done" << std::endl;

    }

    return 0;
}
#else
int main()
{
    std::cout << "This tutorial code needs the xfeatures2d contrib module to be run." << std::endl;
    return 0;
}

