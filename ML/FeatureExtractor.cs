using System;
using System.Collections.Generic;
using System.Drawing; 
using System.IO;
using System.Linq;
using System.Runtime.Serialization.Formatters.Binary;
using Classifier.ML;

namespace Classifier.ML
{
    public class FeatureExtractor
    {
        public int ResizeWidth { get; }
        public int ResizeHeight { get; }
        public int HistBins { get; }


        public FeatureExtractor(int w = 64, int h = 64, int histBins = 16)
        {
            ResizeWidth = w;
            ResizeHeight = h;
            HistBins = histBins;
        }


        public float[] ExtractFeatures(string imagePath)
        {
            using var bmp0 = new Bitmap(imagePath);
            using var bmp = ResizeBitmap(bmp0, ResizeWidth, ResizeHeight);


            var rgbHist = ComputeRGBHistogram(bmp, HistBins);
            var stats = ComputeColorStats(bmp);
            var sobelHist = ComputeSobelHistogram(bmp, HistBins);
            var lbp = ComputeLBP(bmp);


            var features = rgbHist
            .Concat(stats)
            .Concat(sobelHist)
            .Concat(lbp)
            .ToArray();


            return NormalizeFeatures(features);
        }


        float[] NormalizeFeatures(float[] features)
        {
            float averageValue = features.Average();
            float standardVidhulennya = (float)Math.Sqrt(features.Select(v => (v - averageValue) * (v - averageValue)).Average());

            if (standardVidhulennya == 0)
            {
                standardVidhulennya = 1;
            }
            var normalZ= features.Select(v => (v - averageValue) / standardVidhulennya).ToArray();
            return normalZ;
        }


        Bitmap ResizeBitmap(Bitmap src, int width, int height)
        {
            var dst = new Bitmap(width, height);
            using var g = Graphics.FromImage(dst);
            g.DrawImage(src, 0, 0, width, height);
            return dst;
        }


        float[] ComputeRGBHistogram(Bitmap bmp, int bins)
        {
            var histR = new int[bins];
            var histG = new int[bins];
            var histB = new int[bins];
            int w = bmp.Width, h = bmp.Height;


            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    var c = bmp.GetPixel(x, y);
                    histR[c.R * bins / 256]++;
                    histG[c.G * bins / 256]++;
                    histB[c.B * bins / 256]++;
                }


            float[] result = new float[bins * 3];
            int total = w * h;


            for (int i = 0; i < bins; i++)
            {
                result[i] = histR[i] / (float)total;
                result[bins + i] = histG[i] / (float)total;
                result[2 * bins + i] = histB[i] / (float)total;
            }
            return result;
        }


        float[] ComputeColorStats(Bitmap bmp)
        {
            int w = bmp.Width, h = bmp.Height;
            double sumR = 0, sumG = 0, sumB = 0;
            double sumR2 = 0, sumG2 = 0, sumB2 = 0;
            int n = w * h;


            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    var c = bmp.GetPixel(x, y);
                    sumR += c.R; sumG += c.G; sumB += c.B;
                    sumR2 += c.R * c.R; sumG2 += c.G * c.G; sumB2 += c.B * c.B;
                }


            double meanR = sumR / n, meanG = sumG / n, meanB = sumB / n;
            double stdR = Math.Sqrt(Math.Max(0, sumR2 / n - meanR * meanR));
            double stdG = Math.Sqrt(Math.Max(0, sumG2 / n - meanG * meanG));
            double stdB = Math.Sqrt(Math.Max(0, sumB2 / n - meanB * meanB));


            return new float[]
            {
                (float)meanR / 255f, (float)meanG / 255f, (float)meanB / 255f,
                (float)stdR / 255f, (float)stdG / 255f, (float)stdB / 255f
            };
        }

        float[] ComputeSobelHistogram(Bitmap bmp, int histBins)
        {
            int w = bmp.Width, h = bmp.Height;
            double[,] gray = new double[w, h];


            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    gray[x, y] = bmp.GetPixel(x, y).R * 0.299 + bmp.GetPixel(x, y).G * 0.587 + bmp.GetPixel(x, y).B * 0.114;
                }
            }
            double[,] mag = new double[w, h];
            int[,] gx = { { -1, 0, 1 }, { -2, 0, 2 }, { -1, 0, 1 } };
            int[,] gy = { { -1, -2, -1 }, { 0, 0, 0 }, { 1, 2, 1 } };


            for (int y = 1; y < h - 1; y++)
            {
                for (int x = 1; x < w - 1; x++)
                {
                    double sx = 0, sy = 0;
                    for (int j = -1; j <= 1; j++)
                    {
                        for (int i = -1; i <= 1; i++)
                        {
                            sx += gx[j + 1, i + 1] * gray[x + i, y + j];
                            sy += gy[j + 1, i + 1] * gray[x + i, y + j];
                        }
                    }
                    mag[x, y] = Math.Sqrt(sx * sx + sy * sy);
                }
            }

            double maxMag = mag.Cast<double>().Max();

            if (maxMag == 0)
            {
                maxMag = 1;
            }

            var hist = new int[histBins];
            for (int y = 1; y < h - 1; y++)
            {
                for (int x = 1; x < w - 1; x++)
                {
                    hist[(int)(mag[x, y] * (histBins - 1) / maxMag)]++;
                }
            }

            return hist.Select(v => v / (float)((w - 2) * (h - 2))).ToArray();
        }
        float[] ComputeLBP(Bitmap bmp, int bins = 256)
        {
            int w = bmp.Width, h = bmp.Height;
            int[] hist = new int[bins];


            for (int y = 1; y < h - 1; y++)
            {
                for (int x = 1; x < w - 1; x++)
                {
                    var center = bmp.GetPixel(x, y).R;
                    int code = 0;


                    code |= (bmp.GetPixel(x - 1, y - 1).R > center ? 1 : 0) << 7;
                    code |= (bmp.GetPixel(x, y - 1).R > center ? 1 : 0) << 6;
                    code |= (bmp.GetPixel(x + 1, y - 1).R > center ? 1 : 0) << 5;
                    code |= (bmp.GetPixel(x + 1, y).R > center ? 1 : 0) << 4;
                    code |= (bmp.GetPixel(x + 1, y + 1).R > center ? 1 : 0) << 3;
                    code |= (bmp.GetPixel(x, y + 1).R > center ? 1 : 0) << 2;
                    code |= (bmp.GetPixel(x - 1, y + 1).R > center ? 1 : 0) << 1;
                    code |= (bmp.GetPixel(x - 1, y).R > center ? 1 : 0);


                    hist[code]++;
                }
            }


            return hist.Select(v => v / (float)(w * h)).ToArray();
        }

    }
}
