using System;

using System.Collections.Generic;

using System.Linq;

using System.Runtime.Serialization.Formatters.Binary;

using System.Text;

using System.Threading.Tasks;

using Classifier.ML;

using System.IO;

using System.Text.Json;

namespace Classifier.ML

{

    public class KnnClassifier

    {

        private List<DataSample> samples = new List<DataSample>();



        public void Train(IEnumerable<DataSample> samples)

        {

            this.samples = samples.Select(s => new DataSample { Features = (float[])s.Features.Clone(), Label = s.Label }).ToList();

        }



        public void LoadSamples(List<DataSample> samples) => this.samples = samples;

        public List<DataSample> GetSamples() => samples;



        public string Predict(float[] features, int k = 5)

        {

            if (samples.Count == 0)

            {

                throw new InvalidOperationException("Model not trained.");

            }


            var dists = new List<(double dist, string label)>();


            foreach (var s in samples)

            {

                double d = EuclideanDistance(features, s.Features);

                dists.Add((d, s.Label));

            }


            var top = dists.OrderBy(t => t.dist).Take(k);


            var vote = top.GroupBy(x => x.label)

                .Select(g => new

                {

                    Label = g.Key,

                    Weight = g.Sum(x => 1.0 / (x.dist * x.dist + 1e-6))

                })

                .OrderByDescending(x => x.Weight)

                .First();


            return vote.Label;



        }



        double EuclideanDistance(float[] a, float[] b)

        {

            double s = 0;

            for (int i = 0; i < a.Length; i++)

            {

                var diff = a[i] - b[i];

                s += diff * diff;

            }


            return Math.Sqrt(s);

        }

    }


}