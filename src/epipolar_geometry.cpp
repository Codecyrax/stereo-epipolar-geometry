/*
 * Author: Zico (codecyrax)
 * Created: 2023 @ TUGraz
 */
#include "opencv2/core.hpp"
#ifdef HAVE_OPENCV_XFEATURES2D
#include "opencv2/highgui.hpp"
#include "opencv2/features2d.hpp"
#include "opencv2/xfeatures2d.hpp"
#include "opencv2/calib3d.hpp"
#include "opencv2/imgproc.hpp"

#include <iostream>
#include <fstream>
#include <random>

using namespace cv;
using namespace cv::xfeatures2d;
using std::cout;
using std::endl;

enum class AlgorithmType {FUNDAMENTAL, FUNDAMENTAL_RANSAC, ESSENTIAL};

void getCalibMat(std::string file_path, Mat& k_left, Mat& k_right)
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
          if (row_count == 0 && current_word.find("left") != std::string::npos)
          {
              std::cout << " - Found left camera martix" << std::endl;
              k_mat_colum = colum_counter;
          }

          if (row_count == 0 && current_line.find("right") != std::string::npos)
          {
              std::cout << " - Found right camera martix" << std::endl;
              k_mat_colum = colum_counter;
          }

          if (row_count > 0 && colum_counter == k_mat_colum)
          {
            float fvalue = std::stof(current_word);
            
            if( colum_counter == -1)
            {
              k_left.at<float>(row_idx, col_idx) = fvalue;
            }
            else
            {
              k_right.at<float>(row_idx, col_idx) = fvalue;
            }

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
  } 
  else
  {
  std::cerr << "Failed to open file: " << file_path << std::endl;
  } 
}

void getFocalLengthAndPP(Mat k_mat, double& f, Point2d& pp)
{
  double fx = (double)k_mat.at<float>(0,0);
  double fy = (double)k_mat.at<float>(1,1);
  double cx = (double)k_mat.at<float>(0,2);
  double cy = (double)k_mat.at<float>(1,2);

  f = fy/fx;
  pp = Point2d(cx, cy);
};

void readKeypoints(std::string file_path, std::vector<KeyPoint>& keypoints_1, std::vector<KeyPoint>& keypoints_2, 
  Mat& descriptors_1, Mat& descriptors_2)
{
  // Open the file
  cv::FileStorage fs(file_path, cv::FileStorage::READ);

  // Read data
  cv::FileNode keypoints_1_node = fs["keypoints_1"];
  cv::read(keypoints_1_node, keypoints_1);
  cv::FileNode keypoints_2_node = fs["keypoints_2"];
  cv::read(keypoints_2_node, keypoints_2);
  cv::FileNode descriptors_1_node = fs["descriptors_1"];
  cv::read(descriptors_1_node, descriptors_1);
  cv::FileNode descriptors_2_node = fs["descriptors_2"];
  cv::read(descriptors_2_node, descriptors_2);

  // Close the file
  fs.release();
}

std::vector<DMatch> matchDescriptors(Mat descriptors1, Mat descriptors2)
{
    //-- Step 2: Matching descriptor vectors with a FLANN based matcher
    // Since SURF is a floating-point descriptor NORM_L2 is used
    Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create(DescriptorMatcher::FLANNBASED);
    std::vector< std::vector<DMatch> > knn_matches;
    matcher->knnMatch( descriptors1, descriptors2, knn_matches, 2 );

    //-- Filter matches using the Lowe's ratio test
    const float ratio_thresh = 0.7f;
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


void drawLines(const cv::Mat& img1, const std::vector<cv::Point2f>& pts1, 
  const cv::Mat& img2, const std::vector<cv::Point2f>& pts2, const std::vector<cv::Vec3f>& lines,
  cv::Mat& out_img1_epilines, cv::Mat& out_img2_points)
{
  CV_Assert(img1.type() == CV_8UC3 && img2.type() == CV_8UC3);
  CV_Assert(lines.size() == pts1.size() && lines.size() == pts2.size());

  out_img1_epilines = img1.clone();
  out_img2_points = img2.clone();

  for (size_t i = 0; i < lines.size(); ++i)
  {
    cv::Vec3f line = lines[i];
    cv::Point2f pt1 = pts1[i];
    cv::Point2f pt2 = pts2[i];

    cv::Scalar color(rand() % 256, rand() % 256, rand() % 256);

    int x0 = 0;
    int y0 = static_cast<int>(-line[2] / line[1]);
    int x1 = out_img1_epilines.cols;
    int y1 = static_cast<int>(-(line[2] + line[0] * out_img1_epilines.cols) / line[1]);

    cv::line(out_img1_epilines, cv::Point(x0, y0), cv::Point(x1, y1), color, 1);
    cv::circle(out_img1_epilines, pt1, 5, color, -1);
    cv::circle(out_img2_points, pt2, 5, color, -1);
  }
}

std::string getAlgorithmName(std::string input_str, AlgorithmType algo_type)
{
  std::vector<std::string> algos = {"SURF", "SIFT", "ORB", "FAST+BREIF"};
  std::string name;
  for( std::string algo : algos)
  {
    if( input_str.find(algo) != std::string::npos )
    {
      name = algo;
    }
  }

  name += "_";

  switch (algo_type)
  {
  case AlgorithmType::FUNDAMENTAL:
    name += "FUNDAMENTAL";
    break;
  case AlgorithmType::FUNDAMENTAL_RANSAC:
    name += "FUNDAMENTAL_RANSAC";
    break;
  case AlgorithmType::ESSENTIAL:
    name += "ESSENTIAL";
    break;
  }

  return name;
}

const char* keys =
    "{ help h |           | Print help message. }"
    "{ input1 | left08.png   | Path to input image 1. }"
    "{ input2 | right08.png   | Path to input image 2. }"
    "{ calib | cameracal.txt | Path to camera calibration file. }"
    "{ keypoints | keypoints.yml | Path to keypoints file. }"
    "{ output | output_path | Path to for the output files}";

int main( int argc, char* argv[] )
{
  //--------------------------------------------------------------------------------------------------------------------
  // Parser
  CommandLineParser parser( argc, argv, keys );
  std::string calib_path = samples::findFile( parser.get<String>("calib") );
  std::string img1_path = samples::findFile( parser.get<String>("input1") );
  std::string img2_path = samples::findFile( parser.get<String>("input2") );
  std::string keypoints_path = samples::findFile( parser.get<String>("keypoints") );
  std::string output_path = samples::findFile( parser.get<String>("output") );

  std::cout << "\nPath are set to following: " << std::endl;
  std::cout << " - Calibration \t" << calib_path << std::endl;
  std::cout << " - Image 1 \t"     << img1_path << std::endl;
  std::cout << " - Image 2 \t"     << img2_path << std::endl;
  std::cout << " - Keypoints \t"     << keypoints_path << std::endl;

  std::string img1_name = getFilenameFromPath(img1_path);
  std::string img2_name = getFilenameFromPath(img2_path);    

  // Load the two images
  cv::Mat img1 = cv::imread(img1_path);
  cv::Mat img2 = cv::imread(img2_path);
  if ( img1.empty() || img2.empty() )
  {
    cout << "Could not open or find the image!\n" << endl;
    parser.printMessage();
    return -1;
  } 

  // Parse the keypoints file
  std::vector<KeyPoint> kpt1, kpt2;
  std::vector<cv::Point2f> points1, points2;
  std::vector<cv::DMatch> good_matches;
  Mat dsp1, dsp2;

  readKeypoints(keypoints_path, kpt1, kpt2, dsp1, dsp2);
  good_matches = matchDescriptors(dsp1, dsp2);

  for (const auto& match : good_matches) 
  {
    points1.push_back(kpt1[match.queryIdx].pt);
    points2.push_back(kpt2[match.trainIdx].pt);
  }


  //--------------------------------------------------------------------------------------------------------------------
  // Estimate the Fundamental matrix using the good matches

  AlgorithmType matrix_algorithm;

  // TODO: find good parameters here
  const double THRESHOLD(1.2), CONFIDENCE(0.99);

  Mat k_left(3, 3, CV_32FC1);
  Mat k_right(3, 3, CV_32FC1);
  double cam_focal;
  cv::Point2d cam_pp;

  getCalibMat(calib_path, k_left, k_right);
  getFocalLengthAndPP(k_left, cam_focal, cam_pp);

  std::cout << k_left << std::endl;
  std::cout << cam_focal << std::endl;
  std::cout << cam_pp << std::endl;

  std::vector<AlgorithmType> algo_t = {AlgorithmType::FUNDAMENTAL, AlgorithmType::FUNDAMENTAL_RANSAC, AlgorithmType::ESSENTIAL};

  for(AlgorithmType matrix_algorithm: algo_t)
  {
    cv::Mat fundamental_essential_mat;
    switch (matrix_algorithm)
    {
      case (AlgorithmType::FUNDAMENTAL):
        fundamental_essential_mat = cv::findFundamentalMat(points1, points2, cv::FM_8POINT);
      break;

      case (AlgorithmType::FUNDAMENTAL_RANSAC):
        fundamental_essential_mat = cv::findFundamentalMat(points1, points2, cv::FM_RANSAC, THRESHOLD, CONFIDENCE);
      break;

      case (AlgorithmType::ESSENTIAL):
        fundamental_essential_mat = cv::findEssentialMat(points1, points2, cam_focal, cam_pp, cv::RANSAC, CONFIDENCE, THRESHOLD);
      break;
    };

    //--------------------------------------------------------------------------------------------------------------------
    // Draw 20 random matches
    std::vector<cv::Point2f> selected_points1, selected_points2;
    std::random_device rd;
    std::mt19937 generator(rd());
    std::vector<int> random_indices(points1.size());

    std::iota(random_indices.begin(), random_indices.end(), 0);
    std::shuffle(random_indices.begin(), random_indices.end(), generator);
    random_indices.assign(random_indices.begin(), random_indices.begin() + 20);

    for (int i = 0; i < 20; ++i) {
      selected_points1.push_back(points1[random_indices.at(i)]);
      selected_points2.push_back(points2[random_indices.at(i)]);
    }

    //--------------------------------------------------------------------------------------------------------------------
    // Output the images
    std::vector<cv::Vec3f> epilines1, epilines2;
    cv::Mat img1_epilines, img1_points, img2_epilines, img2_points;

    // epilines in image 1 from points of image 2
    cv::computeCorrespondEpilines(selected_points2, 2, fundamental_essential_mat, epilines1);
    drawLines(img1, selected_points1, img2, selected_points2, epilines1, img1_epilines, img2_points);
    
    // epilines in image 2 from points of image 1
    cv::computeCorrespondEpilines(selected_points1, 1, fundamental_essential_mat, epilines2);
    drawLines(img2, selected_points2, img1, selected_points1, epilines2, img2_epilines, img1_points);

 
    // Save the matches and the Fundamental matrix
    std::string algo_name = getAlgorithmName(keypoints_path, matrix_algorithm);
    imwrite(output_path + "task_2_" + algo_name + "_" + img1_name + "_" + img2_name + "_EPI_1.png", img1_epilines );
    imwrite(output_path + "task_2_" + algo_name + "_" + img1_name + "_" + img2_name + "_EPI_2.png", img2_epilines );

    // std::cout << "Fundamental matrix:\n" << fundamental_essential_mat << std::endl;
  }
  
  return 0;

}
#else
int main()
{
    std::cout << "This tutorial code needs the xfeatures2d contrib module to be run." << std::endl;
    return 0;
}
#endif
