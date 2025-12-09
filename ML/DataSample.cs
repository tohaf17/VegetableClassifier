using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Classifier.ML;

namespace Classifier.ML
{
    [Serializable]
    public class DataSample
    {
        public float[] Features { get; set; }
        public string Label { get; set; }
    }
}
